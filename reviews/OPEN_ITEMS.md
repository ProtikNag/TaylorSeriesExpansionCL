# Open items (inconsistencies and suggestions to revisit)

Collected on 2026-12-01 while rewriting Section IV (Experiments) and reviewing it with independent agents
(TNNLS referee, prose editor, fact-checker, fresh associate editor). Final scores for Section IV as written:
writing/argument about 8 to 8.5/10; overall acceptance-readiness 6.5/10, limited by the missing experiments in A.

Full-paper TNNLS self-review (2026-12-02), with its own action list: `reviews/TNNLS_SELF_REVIEW.md`.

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
5. ~~**E7 buffer sweep**~~ DONE 2026-12-02: all cells complete (cluster/results aa756e58); figures redrawn,
   partial-data caveats removed from Section IV-G, Fig. 6 and Fig. 10 captions, and Appendix F.
6. Possible referee asks: a longer or class-incremental sequence where L > 2 could matter; seed x order
   replication (conflicts with the one-seed rule; keep as a stated limitation).

7. **ImageNet-100 appendix (author decision 2026-12-01):** keep `tab:imagenet100` as is for now; the cluster is
   running it. Replace with real numbers if done before the deadline, otherwise drop the subsection and table.

8. **Merge-rule comparison is not like-for-like (found 2026-12-02).** Section IV-E (experiments.tex, "step-size
   selection are shared") and Appendix F ("Every rule uses the same ... step-size search") say all rules share the
   step-size search. In the code the search runs only for the Taylor aggregator (htcl/hierarchy.py:276-277,
   `aggregator == "taylor"`), so FedAvg, FedProx and DiLoCo were single updates with no alpha or local candidate;
   only first-order (`curvature: identity`) shared it. Author decision: rerun E5/E8 with the search for those
   rules, or rescope the text. Not yet changed in the paper.
9. **Controls a TNNLS referee asked for in the method review (2026-12-02):** (a) curvature magnitude, quantiles of
   eta*F_pp per benchmark (the step is close to first order at lambda = 1/eta); (b) canonical fixed order, no
   search (`search: random` or a sorted order), since invariance alone does not need the k! search; (c) search
   without merge (`consolidate: false`, V1) to support the two-model argument; (d) a base learner given the same
   validation data (see A1).
11. **Curvature magnitude and a possible artifact (referee, 2026-12-02).** At lambda = 1/eta the denominator
   1 + eta*F_pp is close to 1 (config comment: SplitMNIST Fisher max ~0.25, so eta*F <= 0.0025), i.e. the merge
   is in effect the first-order step. The 0.57-point second-order gain (Section IV-E) may partly be an RNG
   artifact: the Fisher subset draw (`torch.randperm` in consolidation.py `_subset`) consumes the global torch RNG
   and the H = 0 path skips it, shifting later shuffles. Check: quantiles of eta*F_pp per benchmark from saved
   checkpoints (no training), and a first-order run that consumes the same RNG. The method text now says the
   curvature "corrects the first-order step rather than replacing it" and defers to IV-E; it states no number.
12. **lambda sensitivity (referee).** The paper says HTCL adds no pull strength to tune (lambda = 1/eta); config
   comments report lambda = 1 collapsing SplitMNIST to ~50%. A small lambda sweep would support the choice.

10. L = 3 was also run in E1 on every benchmark (configs/e1_main.yaml): it never gains more than 0.12 points and
   loses up to 2.5 (ER on SplitMNIST). The paper reports depth only on 20 Newsgroups (Table III); the method text
   is now scoped to that.

14. More controls from the method reviews (2026-12-02): joint (multi-task) training of the held group instead of
   the k! sequential orders (1x cost); ||eta*g|| / ||Delta d|| per benchmark from saved checkpoints; an empirical
   check that weights are bitwise identical within an order class (tests/test_htcl_online.py already checks it on a
   toy run); Table III (k, L) reports Std, not Std_task, the paper's primary measure.
15. **Framing for the intro pass.** The method now says the merge is the stronger mechanism and the order search adds
   little (k = 2 vs k = 1: +1.0/+0.5/-0.1 on 20NG). The Introduction still foregrounds "determine the best task
   order", says "Hessian-regularized Taylor expansion" (the method uses a diagonal empirical Fisher, read as a
   per-weight sensitivity, not a Hessian), and calls Proposition (trade-off, heuristic) a "formal guarantee". Related
   Work paragraphs 4-5 restate the method (group search, plastic/stable split, EWC expansion point); trim one copy.
   New citations added in the method: CLS-ER, Lookahead, IMM, Fisher merging, Kunstner et al. (empirical Fisher).

16. Round-8 referee controls: best-of-k! restarts in the arrival order (the order candidates also differ in their
   random minibatch stream, since the code does not reseed between them; separates order selection from
   picking a lucky run); selecting the order after the merge (merge each candidate, keep the best deployed model);
   order selection on the group alone vs all seen tasks.
17. Notation leftovers: Appendix C uses \Acc_t^{(sigma)} (group accuracy) while the method uses \Acc_j(w) (task
   accuracy) and Section IV \Acc_{l,j}; Appendix D's n_G is ambiguous about the buffer and uses d where the method
   Remark uses c (cost of a forward/backward pass).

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

16. **Resolved by the method rewrite (2026-12-02):** B1 (lambda/extra update), B2 (deeper hierarchies), B3
    (dangling loss-landscape ref, g/H data for EWC/SR), B8 (`\ncatch` removed), B12 (L now counts the local model
    everywhere), B13 (knee now Appendix F, k = 2). Intro: broken figure refs, NP-hard, low-rank curvature, stale
    numbers and the "second-order term is essential" claim fixed minimally; the rest of B4 is for the intro pass.
17. Appendix F: "The order search alone would double the cost" contradicts Table overhead (1.2x to 2.6x per
    learner); "5--6 times at k = 3" vs knee data 4.9--6.2x.
18. Abstract: "establish a performance bound on HTCL's expected accuracy, showing that it improves over random
    task orderings" overstates Appendix C (tied to B10, left for the author).
19. Experiments IV-A Memory paragraph was made consistent with the method (the deployed model takes no gradient
    step on the lent reservoir but inherits it through the merge and the local candidate).

## C. Code and configs

1. `configs/e1_main.yaml` and `docs/DESIGN.md` disagree with the cluster runs: Cora 10 epochs (runs: 100);
   20NG 5 tasks at lr 1e-3 (runs: 10 tasks at lr 0.01).

2. Stale code comments and docs: htcl/hierarchy.py:119-120 (reservoir "g and H always cover earlier groups"; they
   do not), :234-236 (short final group "never consolidated"; merge_last defaults True), :354 (consolidation data
   "also used for BN"; BN uses _bn_data). docs/DESIGN.md:125 (default online; it is group), :139 (guard default;
   it is False), :142 (merge_last), :130/:173 (g, H use the reservoir), :192 (news20 5 tasks, lr 1e-3).
   docs/ALGORITHM.md:35 (|grid| should be |grid|+1).

## D. Figures

1. Landscape figure (E4b): ER boundary f0cfe7a4ec44_m0 rendered as the main candidate, DER as the alternative;
   not in the paper. Caveats: the bend comes from the gradient term (first-order endpoint lands at the same place);
   the plain midpoint scores 91.1% vs the kept step's 88.9% on all seen tasks at this boundary.
2. Fig. 2 (method overview, `paper/figures/exp.pdf`): author keeps the old figure for now; the rejected redraws
   are in figures/htcl_overview.py. Its notation differs from the text
   (uppercase W, "Global Models", Delta D, task labels T1..T6 while T counts tasks); the caption maps the two.
3. Appendix figures live in paper/figures/appendix/ (order_forgetting, order_boxes from figures/appendix_e.py;
   knee and buffer from report/htcl_figures.py, copied by hand). Appendix sections live in
   paper/sections/appendix/A_...G_*.tex.

## E. Before submission

Make the repository private; create an anonymized code repository (as for TMLR) without `paper/`, `reviews/`,
`example/`; run `scripts/check_anonymity.sh`; thorough review.

## TNNLS submission rules (2026-12-10)
- [ ] AI-text disclosure: TNNLS requires any AI-generated text to be disclosed in the Acknowledgment and the AI system cited in the sections that use it. Author decision pending; placeholder comment sits after the conclusion in tnnls_main.tex.
- [ ] Anonymous code repository: the abstract still links the identifying GitHub repo (kept on purpose for now). Swap it for the anonymized repo URL before submission.
- [ ] Remove every co-author comment (`\kr{...}`) from the sources before submission; the check runs when Protik asks.
- [ ] Paste the TNNLS Double-Anonymous Review Policy text (cis.ieee.org refuses automated fetches) and re-check the manuscript against it.
