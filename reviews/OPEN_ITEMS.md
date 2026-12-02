# Open items (inconsistencies and suggestions to revisit)

Collected on 2026-12-01 while rewriting Section IV (Experiments) and reviewing it with independent agents
(TNNLS referee, prose editor, fact-checker, fresh associate editor). Final scores for Section IV as written:
writing/argument about 8 to 8.5/10; overall acceptance-readiness 6.5/10, limited by the missing experiments in A.

## A. Decisions and experiments (block a 9/10)

1. **Validation data as memory.** The merge search scores candidates on the validation split of every seen task
   (about 5,000 CIFAR-100 images against N = 500). Section IV now discloses this (Memory paragraph, Scope).
   Options: run the merge search on the replay buffer only, or give the baselines the same selection data.
2. **Selection-matched control.** k = 1 (no order search) already gives most of the gain (Table III), so referees
   will ask for a validation-weighted interpolation between the previous and the current model (same alpha grid,
   same validation data), ideally also compute-matched (about 2x epochs).
3. **EWC / SR + reservoir without HTCL.** Their ~20-point SplitMNIST gain partly comes from the lent reservoir.
   (docs/ALGORITHM.md has a laptop V4 run; not a paper number.)
4. **Merge-rule study on CIFAR-100** (currently SplitMNIST only).
5. **E7 buffer sweep:** CIFAR-100 buffer 1000 pending; DER + HTCL at 200 has 3/20 orders. Redraw with
   `.venv/bin/python report/htcl_figures.py buffer buffer_forgetting` and copy buffer_forgetting.pdf to
   paper/figures/results/. Remove the "3 of 20 finished orders" caveat in Section IV-G when complete.
6. Possible referee asks: a longer or class-incremental sequence where L > 2 could matter; seed x order
   replication (conflicts with the one-seed rule; keep as a stated limitation).

7. **ImageNet-100 appendix (author decision 2026-12-01):** keep `tab:imagenet100` as is for now; the cluster is
   running it. Replace with real numbers if done before the deadline, otherwise drop the subsection and table.

## B. Paper inconsistencies

1. `method.tex`, last paragraph of the update-rule discussion: "decrease lambda and make an extra update on the last
   group" contradicts the step-size merge search and the fixed lambda = 1/eta.
2. `method.tex`: "Empirically, we find that deeper hierarchies (e.g., L = 3) provide improved resistance ..."
   contradicts Table III (L = 2..5 within a point).
3. `method.tex`: dangling `\ref{fig:loss_landscape}` (the old figure was removed); calls lambda the "pull", Section IV
   now does too. The text says g, H use the replay buffer and the group; for EWC/SR they use the group only.
4. Introduction (stale, to be rewritten): refs to removed figures (`fig:ser-results`, `fig:extended`,
   `fig:hier-explanation`); old numbers (67.86%, 70.9%, 33-68%); "NP-hard"; "low-rank curvature";
   "second-order term is essential" (first-order is within a median 0.57 pts); "deeper hierarchies".
5. Appendix "Detailed Setup" tables: 20NG listed as 5 tasks of 4 classes (runs: 10 tasks of 2, lr 0.01);
   check Cora epochs (100) and output sizes. Appendix "Evaluation Metrics" duplicates Section IV-B and uses a
   population std (runs use the sample std).
6. Appendix sections now superseded or unsupported: app:fo-diloco and app:federated (moved to Section IV-E),
   app:small-buffer (now Fig. 6), app:large-scale (ImageNet, 200 permutations claim, C13; no current runs),
   app:main-protocol (notes file `paper/tables/main_results_notes.tex` is generated but not \input).
7. Conclusion is stale; its last two lines spill to page 11.
8. `\ncatch` macro in `paper/macros.tex` is unused (catch-up phase removed).
9. Nomenclature (local/global vs local/hierarchical): author to decide.

10. **UNSOLVED (author thinking): scope of the performance bound.** Appendix C proves only that the order HTCL
    selects is at least as good, on validation data, as a random order inside each group, for the local model trained
    from HTCL's own hierarchical model. method.tex (Thm 1) says "HTCL's performance is never worse, in expectation,
    than encountering tasks in a uniformly random order", which reads as a claim about the deployed model and full
    sequences (SER and iCaRL on SplitMNIST contradict that reading). Author decides how to rescope.
11. **Table tab:mnist_results (Appendix E), order B, row "2":** cells 98/97/51/74/93 average 82.6, but the table
    says 85.8. Present in the original table; the source run is not available. Author to check.
12. **Definition of L conflicts.** method.tex calls the two-model configuration L = 1 (L = number of hierarchical
    models); the code's `levels` counts the local model, Section IV, Table III and Appendix F use L = 2 for the same
    configuration. Pick one convention and update method.tex (or the rest).
13. method.tex: "break-even at k = 3 on SplitMNIST" (old knee) now conflicts with Appendix F (new knee on 20NG,
    saturation at k = 2).
14. ImageNet subsection (kept as is, see A7) conflicts with the rest: AdamW vs SGD in Table hyperparams, 200
    permutations vs 20 orders, class-IL vs "all benchmarks domain-incremental"; ImageNet rows in the setup tables.
15. Appendix E old experiments: datasets, architectures and hyperparameters of the preliminary study are unknown
    here; framed as a prior study. Fill in if the author has them.

## C. Code and configs

1. `configs/e1_main.yaml` and `docs/DESIGN.md` disagree with the cluster runs: Cora 10 epochs (runs: 100);
   20NG 5 tasks at lr 1e-3 (runs: 10 tasks at lr 0.01).

## D. Figures

1. Landscape figure (E4b): ER boundary f0cfe7a4ec44_m0 rendered as the main candidate, DER as the alternative;
   not in the paper. Caveats: the bend comes from the gradient term (first-order endpoint lands at the same place);
   the plain midpoint scores 91.1% vs the kept step's 88.9% on all seen tasks at this boundary.
2. Fig. 2 (method overview, `paper/figures/exp.pdf`): author keeps the old figure for now; the rejected redraws
   are in figures/htcl_overview.py.
3. Appendix figures live in paper/figures/appendix/ (order_forgetting, order_boxes from figures/appendix_e.py;
   knee and buffer from report/htcl_figures.py, copied by hand). Appendix sections live in
   paper/sections/appendix/A_...G_*.tex.

## E. Before submission

Make the repository private; create an anonymized code repository (as for TMLR) without `paper/`, `reviews/`,
`example/`; run `scripts/check_anonymity.sh`; thorough review.
