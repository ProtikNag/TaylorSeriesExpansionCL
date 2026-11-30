"""Rich per-(dataset,method,variant) metrics for the paper, from the logged run artifacts.

Beyond mean accuracy, extracts the views that make the HTCL story concrete for TNNLS:
  - order-robustness: spread across task orders (worst, best, Delta), std, n_unique (within-window invariance)
  - forgetting / transfer: forgetting, BWT, FWT (from the full acc_matrix), final per-task spread
  - Taylor-step (consolidation) behaviour (HTCL only, from htcl_merge):
      merges/run, alpha distribution (reject/partial/full/local), mean effective step,
      merge-gain over no-step, and how often the chosen step beats the replay-trained local
  - compute: wall-clock and HTCL overhead vs the matching base method

    python -m report.rich_metrics configs/e1_main.yaml [--out results/cluster/rich_e1_main.csv]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from htcl.run import plan_jobs, run_dir


def _read(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def transfer_metrics(am: dict, n_outputs_chance: float) -> dict:
    """Forgetting, BWT, FWT from the full time x task accuracy matrix R (R[i][t] = acc on task t
    after the i-th trained task). FWT = mean zero-shot acc on a task just before it is trained,
    minus chance; BWT = mean (final - at-learning) over earlier tasks; forgetting = mean max-drop."""
    R = np.array(am["matrices"]["main"], dtype=float)  # T x T, row = time step (position)
    T = R.shape[0]
    final = R[-1]
    diag = np.array([R[i, i] for i in range(T)])        # acc right after learning each position's task
    forgetting = float(np.mean([(R[i:, i].max() - final[i]) for i in range(T - 1)])) if T > 1 else 0.0
    bwt = float(np.mean([final[i] - R[i, i] for i in range(T - 1)])) if T > 1 else 0.0
    fwt = float(np.mean([R[i - 1, i] - n_outputs_chance for i in range(1, T)])) if T > 1 else 0.0
    return {"forgetting": forgetting, "bwt": bwt, "fwt": fwt,
            "plasticity": float(diag.mean()), "final_spread": float(final.max() - final.min())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    root = run_dir(cfg, {})
    jobs = plan_jobs(cfg, {})

    groups = defaultdict(lambda: {"acc": [], "tf": defaultdict(list), "secs": [],
                                  "merges": [], "alpha": Counter(), "gain": [], "beats_local": []})
    base_secs = {}  # (dataset, bare-method) -> base wall-clock, for overhead
    for j in jobs:
        src = root / (j.get("alias_of") or j["job_id"])
        m, am, t = _read(src / "metrics.json"), _read(src / "acc_matrix.json"), _read(src / "timing.json")
        if m is None or not (src / "DONE").exists():
            continue
        ds, method = j["dataset_label"], j["method_label"].split("|")[0]
        variant = "HTCL" if "htcl" in j["method"] else "base"
        g = groups[(ds, method, variant)]
        g["acc"].append(m["acc"])
        if am is not None:
            chance = 100.0 / max(len(am["matrices"]["main"][0]), 1)  # rough; domain-IL uses 2-class chance
            chance = 100.0 / len(set(j["order"])) if False else chance
            for k, v in transfer_metrics(am, 100.0 / 2 if cfg["datasets"][0].get("scenario") == "domain" else chance).items():
                g["tf"][k].append(v)
        if t is not None:
            g["secs"].append(t["total_seconds"])
            if variant == "base":
                base_secs[(ds, method)] = t["total_seconds"]
        hm = m.get("htcl_merge")
        if hm:
            g["merges"].append(hm.get("merges", 0))
            for aa, c in hm.get("alpha_hist", {}).items():
                g["alpha"][aa] += c
            for e in hm.get("log", []):
                sc = e.get("scores", {})
                if "0.0" in sc:
                    g["gain"].append(sc.get(str(e["alpha"]), sc["0.0"]) - sc["0.0"])
                if "local" in sc:
                    best = max(v for k, v in sc.items() if k != "local")
                    g["beats_local"].append(1.0 if best >= sc["local"] else 0.0)

    rows = []
    for (ds, method, variant), g in sorted(groups.items()):
        acc = np.array(g["acc"])
        row = {"dataset": ds, "method": method, "variant": variant, "n_orders": len(acc),
               "acc_mean": round(acc.mean(), 2), "acc_std": round(acc.std(ddof=1) if len(acc) > 1 else 0, 2),
               "acc_worst": round(acc.min(), 2), "acc_best": round(acc.max(), 2),
               "order_delta": round(acc.max() - acc.min(), 2)}
        for k in ("forgetting", "bwt", "fwt", "plasticity", "final_spread"):
            if g["tf"][k]:
                row[k] = round(float(np.mean(g["tf"][k])), 2)
        if g["secs"]:
            row["wall_s"] = round(float(np.mean(g["secs"])), 1)
            if variant == "HTCL" and (ds, method) in base_secs:
                row["htcl_overhead_x"] = round(np.mean(g["secs"]) / base_secs[(ds, method)], 2)
        if g["merges"]:
            tot = sum(g["alpha"].values()) or 1
            reject = 100 * g["alpha"].get("0.0", 0) / tot
            full = 100 * g["alpha"].get("1.0", 0) / tot
            local = 100 * g["alpha"].get("local", 0) / tot
            row["merges_per_run"] = round(float(np.mean(g["merges"])), 1)
            row["step_reject_%"] = round(reject, 0)
            row["step_partial_%"] = round(100 - reject - full - local, 0)
            row["step_full_%"] = round(full, 0)
            row["step_local_%"] = round(local, 0)
            if g["gain"]:
                row["merge_gain"] = round(float(np.mean(g["gain"])), 2)
            if g["beats_local"]:
                row["beats_local_%"] = round(100 * float(np.mean(g["beats_local"])), 0)
        rows.append(row)

    import pandas as pd
    df = pd.DataFrame(rows)
    out = a.out or f"results/cluster/rich_{Path(a.config).stem}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} rows)")
    cols = [c for c in ["dataset", "method", "variant", "acc_mean", "acc_std", "order_delta",
                        "forgetting", "bwt", "fwt", "merges_per_run", "step_partial_%", "step_full_%",
                        "step_local_%", "beats_local_%", "merge_gain", "htcl_overhead_x"] if c in df.columns]
    print(df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
