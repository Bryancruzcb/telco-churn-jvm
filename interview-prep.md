# Telco Churn — Interview Prep

A study sheet for talking about this project. The numbers below are from the **real** 7,043-row IBM Telco dataset (~27% churn). To reproduce: from `telco-churn/java`, run `bash scripts/fetch_data.sh`, then `rm -f models/churn_model.ser && mvn -q clean package && java -jar target/telco-churn-java.jar train`.

---

## 30-second project pitch

End-to-end customer-churn prediction on the JVM (Java + Oracle's **Tribuo** ML library). It loads the IBM Telco Customer Churn dataset, adds a couple of **engineered features**, trains and compares three models — **logistic regression** (linear baseline), **random forest** (bagging), and **AdaBoost** (boosting) — chooses each model's hyperparameters by a small **grid search scored with 5-fold cross-validation**, **calibrates** the winner's probabilities (Platt scaling), and picks a champion by **ROC-AUC**. A web dashboard shows the model comparison, an explainable single-customer scorer, batch scoring with click-through customer drill-downs and per-segment performance, an interactive threshold/ROC/PR view, and a **retention-ROI calculator** that turns the model into a dollar figure and recommends the value-maximizing targeting threshold. It ships with unit tests, a GitHub Actions CI pipeline, a Dockerfile, and an OpenAPI/Swagger API page. The same feature pipeline serves both training and scoring, and the results are exposed three ways: a CLI, a REST API, and a web **dashboard** with a model-comparison view, a single-customer scorer, and **batch CSV scoring**. The champion is the random forest at **ROC-AUC 0.843** on the held-out test set; in 5-fold cross-validation it's neck-and-neck with AdaBoost (0.830 vs 0.834), with logistic regression at 0.756 against a 0.719 majority-class baseline.

---

## Q1 — Random forest vs XGBoost (and where AdaBoost fits)

**Say this:** "Both are tree ensembles; the difference is *how* they're combined. Random forest is **bagging** — many deep trees grown independently in parallel on bootstrap samples with random feature subsets, then averaged. That decorrelation cuts **variance**, so it's robust with little tuning. XGBoost is **gradient boosting** — shallow trees grown **sequentially**, each fitting the gradient of the loss left by the ensemble so far, with a learning rate plus L1/L2 regularization. Boosting attacks **bias**, so it usually wins on tabular data but needs more tuning and early stopping."

One-liner: *RF = independent strong trees averaged (parallel, variance ↓); boosting = weak trees in sequence, each fixing the last (sequential, bias ↓).*

Where AdaBoost sits: it's the **original boosting** algorithm — same "sequential, error-focused" family as XGBoost, but simpler (reweights examples instead of fitting gradients). I used it as my boosting model because XGBoost wouldn't run on my machine (see Q3).

---

## Q2 — AdaBoost: what, how, why

**What:** AdaBoost (Adaptive Boosting) combines many **weak learners** — here, shallow decision trees — into one strong classifier. Tribuo implements the multiclass **SAMME** variant.

**How:** It trains weak learners **one at a time**. After each round it **increases the weight of the misclassified examples**, so the next tree is forced to focus on the hard cases. Each weak learner earns a say (an `alpha`) proportional to its accuracy, and the final prediction is an **accuracy-weighted vote** of all of them.

**Why (in this project):** I wanted a boosting model to contrast with the bagging-based random forest, but without XGBoost's native-library problem. AdaBoost is **built into Tribuo, pure-JVM, and runs anywhere** (including Apple Silicon), so it gave me the bagging-vs-boosting comparison on the exact same data and evaluation harness. My weak learner is a depth-4 CART tree, boosted for 200 rounds.

**AdaBoost vs random forest:** bagging (parallel, deep, independent, averaged → variance ↓) vs boosting (sequential, shallow, error-weighted → bias ↓).

**AdaBoost vs XGBoost / gradient boosting:** both boost sequentially, but AdaBoost reweights **examples** by error (equivalent to minimizing exponential loss), while gradient boosting fits each tree to the **gradient of a differentiable loss** and adds shrinkage, column subsampling, and regularization. XGBoost is the more general, regularized, usually-stronger cousin.

**Honest weakness to mention:** because AdaBoost keeps up-weighting the points it gets wrong, it's **sensitive to noisy data and mislabeled outliers** — it can chase them. That's a good, self-aware point to raise before the interviewer does.

---

## Q3 — AdaBoost in STAR format (your story)

**Situation —** My churn project compared logistic regression and a random forest in Tribuo. I wanted a **boosting** model too, to contrast with the bagging-based forest. The obvious choice, XGBoost, wouldn't run: Tribuo 4.3.1 bundles an `xgboost4j` build with **no Apple-Silicon native library**, so it failed to load on my M-series Mac.

**Task —** Add a boosting model so I could demonstrate the bagging-vs-boosting trade-off on the same data and evaluation pipeline — **without** introducing a fragile native dependency or breaking the build on my machine.

**Action —** I used Tribuo's built-in **AdaBoost (SAMME)**, boosting a shallow CART decision-tree weak learner (depth 4, 200 rounds) through the **identical feature pipeline and evaluation code** as the other models. I kept the champion-selection rule (highest ROC-AUC) unchanged so all three models are judged the same way. It's pure-JVM and deterministic — no native libraries.

**Result —** I now have a real boosting model in the dashboard next to logistic regression and random forest, so I can speak to the bagging-vs-boosting trade-off with **my own numbers**: in 5-fold CV, AdaBoost (0.834) and the random forest (0.830) come out neck-and-neck — and I reframed the XGBoost limitation as a deliberate engineering decision (portable, reproducible, no broken build) instead of a gap.

---

## Q3b — A bug I caught and fixed (my strongest debugging story)

After switching to the real dataset, the dashboard showed AdaBoost at a flat **ROC-AUC 0.500** — a coin flip — while the random forest hit 0.843 on the same data. Lead with this: it shows you debug ML systems, not just call `.fit()`.

**Situation —** One of my three models was silently broken: AdaBoost scored exactly 0.500 and predicted *zero* churners, even though a single decision tree on the same data worked fine.

**Task —** Figure out why a 200-round boosted ensemble was strictly worse than one of its own weak learners.

**Action —** I wrote a throwaway diagnostic that dumped each model's raw output. The bare weak tree gave graded probabilities and flagged ~313 churners; the AdaBoost ensemble returned P(churn) = 0.0 for *every* customer. The clue was that only AdaBoost was affected. AdaBoost normalises the example weights to sum to 1.0, but my weak learner used `minChildWeight = 5.0` ("≥5 examples per leaf") — harmless under the unit weights a random forest uses, but under normalised weights the whole dataset only sums to 1.0, so no split could ever reach 5.0. Every weak learner collapsed to a single root node predicting the majority class. I lowered `minChildWeight` to a tiny floor and added a regression test asserting no model's AUC can drop below 0.65.

**Result —** AdaBoost jumped from 0.500 to **0.834**, neck-and-neck with the random forest — so the bagging-vs-boosting comparison is real, and a unit test guarantees it can't silently regress.

One-liner: *a hyperparameter that's harmless under a random forest's unit weights silently broke the model under AdaBoost's normalised weights; I caught it because only one model collapsed, fixed the floor, and added a test so it can't come back.*

---

## Q4 — Which evaluation metric did you prioritize?

**Say this:** "I pick the champion by **ROC-AUC** because it's **threshold-independent** — it measures how well the model *ranks* churners above non-churners, so I can compare models before committing to a cutoff, and it isn't fooled by class imbalance the way accuracy is. Then for deployment I look at **recall and precision at a chosen threshold**, and I'd reach for **PR-AUC** when the positive class is small, since it's more informative than ROC-AUC under imbalance."

Soundbite: *AUC to choose the model, recall/precision at a business threshold to deploy it, never accuracy alone.*

Imbalance footnote: on the real Telco data (~27% churn) a "predict everyone stays" model scores ~73% accuracy and is useless — that's the classic reason accuracy is a trap, and your dashboard's baseline metric makes exactly this point. (Run `scripts/fetch_data.sh` so you're on the real ~27%-churn data, not the synthetic sample.)

---

## Q5 — Recall vs precision in churn?

**Say this:** "It's a cost trade-off. A **false negative** is a churner I missed — a lost customer, and acquisition costs far more than retention. A **false positive** is flagging someone who'd have stayed — the cost of a retention offer or call I didn't need. I usually lean toward **recall**, because missing a churner costs more than a wasted outreach — but precision matters when the intervention is expensive (discounts erode margin) or the retention team has limited capacity. So in practice the metric is **precision@k / recall@k**: rank by risk and work down as far as the budget allows."

Tie to the build: *that's exactly what the HIGH / MEDIUM / LOW risk tiers do — the HIGH bucket is a precision-at-the-top call list.* Best close: *assign costs to false positives and false negatives and pick the threshold that maximizes expected value.*

---

## Likely follow-ups (rapid-fire)

- **How would you handle class imbalance?** Class weights / re-weighting, resampling (SMOTE/undersampling), threshold tuning, and judging with PR-AUC and recall@k rather than accuracy.
- **ROC-AUC vs PR-AUC?** ROC-AUC can look optimistic when positives are rare because it rewards ranking lots of easy negatives correctly; PR-AUC focuses on the positive (churn) class, so it's more honest under imbalance.
- **Why not accuracy?** Imbalance — the trivial "stay" baseline already scores high; accuracy hides whether you actually catch churners.
- **How does the random forest avoid overfitting?** Averaging many decorrelated trees (bootstrap rows + random feature subset per split) cancels individual trees' variance; key knobs are number of trees, feature-subset size, and min-leaf size.
- **Risk tiers → action?** HIGH = proactive retention offer/call first; MEDIUM = monitor / lighter touch; LOW = no spend. It turns a probability into an operations queue.
- **Why was XGBoost excluded?** Tribuo 4.3.1 ships `xgboost4j 1.6.2` with no Apple-Silicon native binary; rather than break the build I used AdaBoost for the boosting comparison — a deliberate portability choice.
- **What did you engineer?** Two derived features computed in one place (so training and scoring can't drift): `numAddons` (count of the six add-on services subscribed — more services, lower churn) and `avgMonthlySpend` (TotalCharges ÷ tenure, lifetime average spend).
- **Did you calibrate the probabilities?** Yes — Platt scaling (`sigmoid(a·score + b)`) fit on the held-out set, so the displayed churn % is trustworthy (≈70% shown ⇒ ≈70% actually churn). It's monotonic, so it doesn't change ROC-AUC or the ranking — only the probability values (and the risk-tier cut-offs that act on them).
- **What's the business impact?** I built a retention-ROI view: given the cost of an offer, the value of a retained customer, and the offer's save rate, it computes — on held-out data — how many customers to target, expected churners retained, net value (revenue saved − campaign cost), and ROI, and it sweeps the threshold to find the value-maximizing operating point. So the model's output is a prioritized call list with an expected dollar return, not just a probability. The "save rate" and customer value are assumptions the business owns; I expose them as inputs rather than hard-coding them.
- **How did you tune?** A small grid search per model — random-forest feature fraction (0.3 / 0.5) × min-leaf size (2 / 5 / 10), and AdaBoost weak-learner depth (3 / 4) — with each config scored by 5-fold repeated hold-out cross-validation (mean ± std ROC-AUC). The best config per family is then retrained on the main split. The ± std also tells me whether one model's edge over another is real or just noise.
- **Reproducibility / leakage?** Fixed train/test split with a seed; the *same* `DataLoader` encodes features for training and scoring, so there's no train/serve skew; numeric standardization is fit on training data only.

---

*Generated as a study aid for the telco-churn project. Update the `≈` numbers after your next training run (`train` in the app).*
