# TNNLS self-review of the HTCL manuscript

Date: 2026-12-02. Reviewed build: `paper/tnnls_main.pdf` at commit 079f0f70 (19 pages). The ImageNet appendix was
left out of scope (cluster run pending). Work through the items one by one and mark each **done** with the commit.

## Verdict

Major Revision, with a real risk of Reject. About 6/10 at TNNLS. The empirical work is above the usual bar. Three
issues a careful referee will raise hold it back (M1 to M3), and a few errors in the current text make those
issues look worse (M4).

## Strengths

- Clear problem. Task-order sensitivity is a well-defined gap, and the method section now defines it formally:
  expected accuracy over orders and the per-task spread.
- Protocol stronger than most CL papers: 7 base learners on 4 benchmarks across three data types, all on the same
  task orders; each order paired with itself (393 of 461 pairs improve); Wilcoxon over order classes with Holm
  correction; equal deployed buffers.
- Consistent effects: forgetting falls 2.7 to 4.6x on every benchmark; per-task spread falls in 27 of 28 pairs;
  all 7 learners improve significantly on CIFAR-100.
- Analyses that explain where the gain comes from: recency curves (Fig. 3), step sizes the merge picks (Table II),
  buffer sweep (Fig. 6), group size and depth (Table III).
- Candid limitations: lost plasticity, validation-data access and the single seed are disclosed.

## Major concerns (most damaging first)

### M1. Access to validation data is the obvious alternative explanation
HTCL picks every merge using validation data from every seen task, about 1,200 labelled samples per task on
SplitMNIST, while the baselines get a 50-sample buffer. A referee will ask whether giving the baselines the same
data (checkpoint selection, early stopping or a larger buffer) closes the gap. Disclosing it as a limitation does
not answer that.
- Fix: validation-data control for the baselines (OPEN_ITEMS A17). Needs the cluster.

### M2. The headline contribution and the evidence do not match
- Title and abstract sell "second-order consolidation" and a "Hessian-regularized Taylor expansion".
- The paper's own numbers: first-order 84.4 vs second-order 84.8 (median gain 0.57 points); the method concedes
  that with eta*H << 1 the merge is a validation-chosen interpolation plus one gradient step.
- Table III: the merge at k = 1 gives most of the gain, so the order search adds little.
- A referee will conclude the gain comes from a stable model whose interpolation step is chosen on validation data.
- Fix: plain interpolation / EMA baseline with its step chosen on validation data (cluster); measure eta*F
  quantiles (A9); then reframe the contribution around consolidation into a stable model, with the second-order
  step as a refinement, if the curvature matters little.

### M3. The theory is overstated
Theorem 2 says HTCL "is never worse, in expectation, than random order" and "typically yields strictly better
performance". Appendix C proves only that a maximum is at least an average, for the local model's accuracy on the
group's validation data. Nothing about the deployed model's test accuracy; nothing proves "typically strictly
better". The abstract's "establish a performance bound ... showing that it improves over random task orderings"
repeats the overclaim.
- Fix: narrow Theorem 2 and the abstract to what Appendix C proves. Author decision (Theorem 1/2 scope, UNSOLVED).

### M4. Two statements in the paper are false
- Fig. 5 caption and Section IV-E say the federated rules got the same step-size search. The code ran it only for
  the Taylor rule (OPEN_ITEMS A8), so the 5 to 7 point gap over FedAvg, FedProx and DiLoCo is not like-for-like.
  Fix: rerun the federated rules with the search (cluster), or rescope the claim.
- Fig. 1 caption says HTCL "raises mean accuracy in every case". Table I shows three drops: SER on SplitMNIST,
  iCaRL on SplitMNIST and on 20 Newsgroups. Fix: caption text (laptop).

### M5. The empirical scope is thin for 2026
- Small backbones; CIFAR-100 in an uncommon domain-incremental setup with absolute accuracies of 16 to 37%.
- No class-incremental setting, no pretrained models, no baseline newer than about 2022 (e.g. X-DER, CLS-ER as a
  baseline, GCR).
- Single training seed. Cora has only 3 order classes and is not tested.
- Std of mean accuracy rises in 9 of 28 pairs; the text handles it, but it weakens "reduces order sensitivity" as
  stated in the abstract.

### M6. The plasticity cost is large
On CIFAR-100 learning accuracy falls from 70.8 to 43.4, and the last task ends at 34.1% instead of 76.9%.
Referees will read this as a stability-plasticity trade-off; a baseline with a lower learning rate or an EMA model
might land at a similar point.

## Minor issues

- m1. "Up to 22% variance in real-world deployments" is cited to De Lange & Tuytelaars (a prototype-learning
  paper), appears twice (intro and contributions), and looks unsupported.
- m2. The conclusion was never updated: "principled ... across multiple timescales" and "long task horizons" are
  not supported by the experiments. Reads as boilerplate.
- m3. Related work is thin: about 34 references. Missing theory on task order in CL (linear-regression forgetting
  analyses of ordering, task-similarity and curriculum work from 2022 to 2025) and recent model-merging and
  weight-averaging work for CL.
- m4. Length. The TNNLS limit is 10 pages, maximum 15 with $200 per overlength page, excluding supplementary
  material. The PDF is 19 pages (body to p11, appendices p12 to p18, references p18 to p19). Appendices must move
  to supplementary material; the main text then is about 12.5 pages, so cut about 2.5 pages to avoid charges.
- m5. H_pp is never defined: it is first used at `method.tex:106` before the Hessian is replaced by the diagonal
  Fisher, and the Fisher paragraph (`method.tex:108`) never names its entries. Fix: one defining sentence at 108;
  "for a diagonal H, a weight with H_pp >> lambda" at 106.

## Action list (value per unit of effort)

| # | Action | Cluster? | Status |
|---|---|---|---|
| 1 | Fix Fig. 1 caption, Fig. 5 / IV-E claim, the 22% claim, H_pp definition (M4, m1, m5) | No | open |
| 2 | Narrow Theorem 2 and the abstract to what Appendix C proves (M3) | No, author call | open |
| 3 | Validation-data control for the baselines (M1) | Yes | open |
| 4 | Plain interpolation / EMA baseline, step chosen on validation data (M2, M6) | Yes | open |
| 5 | Rerun federated rules with the same step-size search (M4, A8) | Yes | open |
| 6 | Reframe the contribution if 3 and 4 show curvature matters little (M2) | No | open |
| 7 | Rewrite the conclusion (m2) | No | open |
| 8 | Expand related work (m3) | No | open |
| 9 | Move appendices to supplementary, cut about 2.5 pages (m4) | No | open |
| 10 | Scope: newer baselines, class-incremental or pretrained setting, if time allows (M5) | Yes | open |
