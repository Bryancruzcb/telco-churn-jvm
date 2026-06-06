# Telco Churn — Improvement Plan

**Goal:** turn this from "an ambitious build that's quietly broken" into a project recruiters click on, interviewers ask about, and you can defend line-by-line.

**Positioning:** data science **+** engineering. Most DS portfolios are a notebook; most eng portfolios have no ML. You've built a real model *and* wrapped it in an API, web UI, tests, CI, and Docker. That combination is rare and is your edge — the plan leans into it.

**Scope chosen:** go big (3–4+ weeks), including a second dataset, MLOps touches, and a written case study.

---

## 1. Where it stands today (honest read)

### What's genuinely strong — keep and showcase
- **End-to-end on the JVM with Tribuo** — not a notebook. Clean package split (`data` / `model` / `scoring` / `cli` / `api`), single-responsibility classes, immutable value types, pure functions.
- **Three delivery surfaces** — CLI, REST API (`/predict`, `/explain`, `/predict/batch`, `/eval`), and a web dashboard with single + batch scoring.
- **Real ML rigour** — grid search scored by 5-fold cross-validation, Platt probability calibration, ROC-AUC-based champion selection, engineered features computed once so train/serve can't drift.
- **Business framing built in** — a retention-ROI calculator that turns scores into expected dollars and finds the value-maximising threshold. This is the thing most candidates *can't* do.
- **Engineering hygiene** — JUnit tests, GitHub Actions CI (`mvn clean package` on JDK 25), Dockerfile, and clean `.gitignore` (build artifacts, models, and datasets are correctly excluded).

### What's hurting it right now — fix before it goes on the resume
1. **It's reporting numbers from the 1,500-row synthetic sample, not real data.** `reports/metrics.json` shows `train_size: 1200, test_size: 300` (= the synthetic 1,500). The real 7,043-row IBM file is already sitting in `java/data/` — it just hasn't been retrained on. Headline ROC-AUC is **0.74**; this dataset routinely yields **~0.84**.
2. **AdaBoost is completely broken.** In `metrics.json` it's `precision 0, recall 0, f1 0, roc_auc 0.5` — it predicts the majority class for everyone and produces non-discriminative scores. Your `interview-prep.md` leans *heavily* on the AdaBoost story, so a broken AdaBoost is a credibility landmine if anyone runs it.
3. **Logistic regression is degenerate** on the synthetic data (recall 1.0 / precision 0.5 = "everyone churns"). Likely a synthetic-data + few-iterations artifact; re-check after the real-data retrain.
4. **It's not on GitHub.** One local commit, **no remote**, plus uncommitted changes. Recruiters literally cannot see it. This is the single biggest visibility gap.
5. **No live demo** — even though the Dockerfile makes one almost free.
6. **The README still says "not compiled in the authoring environment"** with `BUILD NOTE` caveats. Verify it builds cleanly, then delete those warnings — they read as "this might not work."
7. **Stale Python plan + inaccurate resume bullets.** `churn-prediction-project-plan.md` describes a Python/sklearn/Streamlit project you didn't build, and its résumé bullets cite numbers (0.84 AUC, 78% recall, deployed Streamlit app) the current Java build doesn't hit. Don't ship those bullets as-is.

---

## 2. Prioritised roadmap (impact × effort)

| # | Action | Why it matters | Effort | Impact |
|---|--------|----------------|--------|--------|
| 1 | Retrain on the real 7,043-row dataset | Every number on the resume/dashboard must be real and defensible | S | 🔴 critical |
| 2 | Fix AdaBoost (or land real XGBoost) | Your interview story depends on it being true | M | 🔴 critical |
| 3 | Push to GitHub (public) + polished README | Recruiters can't see what isn't there | S | 🔴 critical |
| 4 | Deploy a live demo, link at top of README | A clickable demo is the #1 standout move | M | 🟠 high |
| 5 | Add an AUC-floor regression test | Stops the model silently rotting again; pure eng signal | S | 🟠 high |
| 6 | Rewrite resume bullets to match reality | Honest, specific, results-first | S | 🟠 high |
| 7 | EDA write-up + charts (DS framing) | The "who churns and why" story recruiters probe | M | 🟠 high |
| 8 | MLOps touches (logging, drift, model card, registry) | Backs the "engineering" half of the hedge | M–L | 🟡 medium |
| 9 | Second dataset through the same pipeline | Proves it generalises, not dataset-specific | M | 🟡 medium |
| 10 | Written case study / blog + demo GIF | Turns the repo into a story you control | M | 🟡 medium |

S ≈ hours · M ≈ 1–3 days · L ≈ 4+ days

---

## 3. Phase 0 — Make it honest & visible (this weekend)

> Nothing else matters until the numbers are real and the repo is public. Don't skip ahead.

### 0.1 Retrain on the real dataset
The data is already fetched. Confirm and retrain:
```bash
cd telco-churn/java
wc -l data/WA_Fn-UseC_-Telco-Customer-Churn.csv   # expect 7044 (incl. header)
# if it's ~1501, re-fetch the real one:
bash scripts/fetch_data.sh

rm -f models/churn_model.ser            # force a fresh train
mvn -q clean compile exec:java          # trains, writes reports/metrics.json
```
**Confirm it took:** open `reports/metrics.json` and check `train_size ≈ 5634`, `test_size ≈ 1409`, and `baseline_accuracy ≈ 0.73` (not 0.50). If you still see 1200/300/0.50, it trained on synthetic — check the `--data` path resolves to the 7,043-row file.

### 0.2 Diagnose & fix AdaBoost
Work the ladder in order; stop when it's healthy (recall > 0, AUC clearly > 0.5):
1. **Re-check after the real-data retrain first** — the degeneracy may be a synthetic-data artifact.
2. **If still flat:** the SAMME weak learner is mis-sized. In `ModelTrainer.adaBoost(...)` try a shallower stump (`weakDepth = 1`) with more rounds, and lower `minChildWeight` (currently `5.0f`) so splits aren't starved on the minority class.
3. **Check score extraction.** Confirm `AucCalculator.churnScore(...)` reads the churn-label score from the ensemble's `getOutputScores()`. AdaBoost's `VotingCombiner` can emit hard 0/1 votes → flat scores → AUC 0.5. If so, use a combiner/weak-learner that yields graded probabilities, or derive the score from the weighted vote margin.
4. **Better option — land real XGBoost.** Tribuo 4.3.1 bundles an `xgboost4j` with no Apple-Silicon native lib (your documented reason for AdaBoost). Try a newer `xgboost4j` with an `aarch64` macOS binary, or run training on the Linux x86 CI/Docker image where the bundled binary works. A *real* boosting model makes the RF-vs-XGBoost interview answer stronger and removes the "I had to substitute" caveat.
5. **Either way:** keep AdaBoost *or* XGBoost, but make sure whatever ships is non-degenerate and the `interview-prep.md` story matches what's actually in the repo.

### 0.3 Verify the build is real, then de-risk the README
```bash
mvn -B -ntp clean package      # must pass: compile + tests + fat jar
java -jar target/telco-churn-java.jar serve   # open http://localhost:8080, click all 3 tabs
```
Once it builds and runs cleanly, **delete** the "⚠️ not compiled in the authoring environment" banner and the `BUILD NOTE` caveats from `java/README.md`. Replace with a one-line "Build status: passing (CI)" + badge.

### 0.4 Push to GitHub
```bash
# create an EMPTY public repo named telco-churn-jvm on github.com first, then:
cd telco-churn
git add -A && git commit -m "Real-data retrain, AdaBoost fix, README polish"
git remote add origin https://github.com/<you>/telco-churn-jvm.git
git push -u origin main
```
Check the **Actions** tab goes green. A green CI badge on a public repo is free credibility.

**Phase 0 done when:** real metrics in the dashboard, all models non-degenerate, `mvn package` passes, repo is public, CI is green.

---

## 4. Phase 1 — Make it credible & polished (week 1)

### 1.1 Deploy a live demo
The Dockerfile does the hard part. Pick one:
- **Google Cloud Run** — great for a container; scales to zero; generous free tier. `gcloud run deploy --source .` Give it ~1 GB RAM (Tribuo + model).
- **Fly.io** — `fly launch` reads the Dockerfile; one small always-on VM.
- **Render / Railway** — connect the repo, it builds the Dockerfile.

Watch the memory footprint (the model is ~10 MB; JVM + Tribuo wants headroom). Put the **live URL at the very top of the README** with a one-line pitch. If you'd rather not run a server 24/7, record a 20–30s GIF of the dashboard instead — but a real URL beats a GIF.

### 1.2 README overhaul (recruiters skim this first)
Structure, top to bottom:
1. **Title + one-line pitch** — e.g. *"Churn prediction on the JVM: 0.8x ROC-AUC, calibrated probabilities, served via REST + dashboard, with a retention-ROI calculator."*
2. **Live demo link** + a screenshot/GIF of the dashboard.
3. **Problem** — what churn costs a telco; why ranking at-risk customers helps.
4. **Key findings** — 3–4 EDA insights with 2 charts (from Phase 2.4).
5. **Approach** — a small pipeline diagram: clean → engineer → CV/grid search → calibrate → evaluate → serve.
6. **Results** — model-comparison table (precision/recall/F1/AUC) + the baseline-accuracy point + confusion matrix.
7. **Business impact** — screenshot of the ROI calculator; one "so what" paragraph.
8. **Run it** — Docker one-liner + `mvn` path.
9. **Architecture & design** — your package layout and the OOP/FP notes (already written — good).
10. **Tech stack** — short.

### 1.3 Lock the model with a test
Add a JUnit test that trains on the real data with the fixed seed and asserts: best-model `rocAuc > 0.80`, and **every** model has `recall > 0` and `rocAuc > 0.6` (this would have caught the AdaBoost bug). This is exactly the kind of "I write tests around my models" signal that separates the eng-leaning candidate.

### 1.4 Rewrite the resume bullets — see Section 7.

**Phase 1 done when:** live URL in README, README tells the whole story with charts, regression test guards AUC, bullets updated.

---

## 5. Phase 2 — Make it stand out / add depth (weeks 2–3)

- **Real boosting model** (if not already done in 0.2) — XGBoost or Tribuo gradient boosting, so the bagging-vs-boosting comparison uses your own real numbers.
- **EDA narrative + charts.** Pragmatic move that also re-bridges to the "data science" framing: a small `notebooks/01_eda.ipynb` (Python/pandas) on the real CSV producing 4–5 charts (churn by contract type, by tenure, by monthly charges, by payment method) + a written "3 findings" paragraph. Save figures to `reports/figures/` and embed in the README. This gives you the "who churns and why" story interviewers always ask for — which a pure-Java pipeline tends to skip.
- **Deeper explainability.** You already have per-customer drivers; add a **global feature-importance** chart (permutation importance or the RF importances) to the dashboard and README, translated to plain English.
- **MLOps touches** (these back the engineering half):
  - **Prediction logging** — append every `/predict` call (inputs + score + timestamp) to a JSONL file or SQLite. "I log predictions for monitoring."
  - **Drift check** — a small job comparing live input feature distributions to the training distribution (PSI or a KS test) and flagging drift.
  - **Model versioning / registry** — stamp each saved model with a version + the metrics it was trained with; keep a `MODELS.md` changelog. Don't overwrite `churn_model.ser` blindly.
  - **One-command reproducibility** — a `Makefile` (`make data`, `make train`, `make serve`, `make test`) so a reviewer runs one thing.
  - **Model card + data card** — `MODEL_CARD.md` (intended use, metrics, limitations, fairness note on the gender/SeniorCitizen columns) and a short data card. Signals maturity.

**Phase 2 done when:** a real boosting model, EDA story + charts, global importances, and 2–3 of the MLOps items are in.

---

## 6. Phase 3 — Generalise & tell the story (week 3–4)

- **Second dataset through the same pipeline.** Run a Bank Customer Churn or a SaaS-subscription churn set through your loader/trainer/eval. Add a `Schema` for it (your single-source-of-truth design makes this clean). Now you can say *"the pipeline generalises across domains,"* not *"I tuned one Kaggle file."*
- **Written case study / blog post.** 800–1,200 words on dev.to / Medium / your site: the problem, why JVM + Tribuo, the AdaBoost-vs-XGBoost engineering decision, calibration, and the ROI framing. Link it from the README. This is the artifact you send recruiters; it controls the narrative.
- **Demo walkthrough** — a 60–90s Loom or GIF clicking through dashboard → single score → batch upload → ROI calculator.

**Phase 3 done when:** two datasets supported, a published write-up linked in the README, and a demo recording.

---

## 7. Resume bullets (rewrite — fill numbers after the real-data retrain)

Lead with action → result → business value; name the stack only once. **Use real numbers from your retrained dashboard.**

- Built an end-to-end customer-churn system in **Java (Tribuo)** on 7,043 telecom customers — cleaning, engineered features, 5-fold cross-validated grid search, and **Platt-calibrated** probabilities — achieving **~0.8x ROC-AUC** vs a ~0.73 majority-class baseline.
- Compared logistic regression, random forest (bagging), and **gradient boosting**, selecting the champion by threshold-independent **ROC-AUC** and tuning the operating threshold on a **cost-of-false-negative-vs-false-positive** basis.
- Shipped the model three ways — **REST API, CLI, and a web dashboard** — with **JUnit tests, GitHub Actions CI, and Docker**, and a **retention-ROI calculator** that converts risk scores into expected dollars and a value-maximising target list.
- *(after deploy)* **Deployed a live demo** (Docker → Cloud Run) and documented the system with a model card and a written case study.

**LinkedIn one-liner:** *"Churn prediction on the JVM — calibrated ML served via REST + dashboard, with tests, CI, Docker, and a retention-ROI model. [live demo] [repo]."*

---

## 8. Interview readiness

- **Update `interview-prep.md` with the real numbers** once retrained, and make the boosting section match what actually ships (AdaBoost *or* XGBoost — not a story about one while the other is in the repo).
- Rehearse the **5 questions you're guaranteed**: RF vs boosting; why ROC-AUC to choose / recall-precision to deploy; how you handled imbalance; how you prevented leakage (same `DataLoader` for train + serve, scalers fit on train only); and the business question — *"what would you actually do with these predictions?"* (rank → target HIGH tier → A/B test the retention offer → measure incremental save rate).
- Your **best differentiator answer:** the ROI calculator. Practice walking through how you turn a probability into a prioritised call list with an expected dollar return, and that save-rate/customer-value are inputs the business owns, not constants you hard-coded.

---

## 9. Do-this-first checklist

```
[ ] Retrain on the real 7,043-row dataset; confirm train_size ~5634 in metrics.json
[ ] Fix AdaBoost (or land real XGBoost); no model is degenerate
[ ] mvn clean package passes; serve works; remove "not compiled" warning
[ ] Push to a PUBLIC GitHub repo; CI green; add badge
[ ] Deploy live demo; put URL at top of README
[ ] Add AUC-floor regression test
[ ] Rewrite the 3–4 resume bullets with real numbers
[ ] Then: EDA charts → MLOps touches → second dataset → write-up
```

---

*Reality check baked in: don't put a number on your resume that your dashboard can't reproduce on a fresh `git clone` + retrain. The whole point of this project is that you can defend every claim.*
