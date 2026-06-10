# Telco Customer Churn — end-to-end ML on the JVM

[![CI](https://github.com/Bryancruzcb/telco-churn-jvm/actions/workflows/ci.yml/badge.svg)](https://github.com/Bryancruzcb/telco-churn-jvm/actions/workflows/ci.yml)
![Java](https://img.shields.io/badge/Java-25-orange)
![Tribuo](https://img.shields.io/badge/ML-Tribuo%204.3.1-blue)

Predicts telecom customer churn at **0.843 ROC-AUC** and turns the predictions into a prioritized, dollar-quantified retention plan — built end to end on the JVM (Java + Oracle's [Tribuo](https://tribuo.org)) and served as a CLI, a REST API, and an interactive web dashboard, with unit tests, GitHub Actions CI, and Docker.

**▶ Live demo:** _coming soon — deploying to Render_
**📂 Repo guide:** [`java/`](java/README.md) (full dev guide & design notes) · [`interview-prep.md`](interview-prep.md)

> Not a notebook — a deployable system. The same feature pipeline trains and serves the model, three model families are compared with cross-validation, probabilities are calibrated, and the output is exposed three ways with a retention-ROI calculator on top.

## Screenshots

> Captured from the running dashboard (`serve` → http://localhost:8080). Add PNGs to `docs/screenshots/`.

![Model dashboard](docs/screenshots/dashboard.png)
![Single-customer scorer](docs/screenshots/scorer.png)
![Retention-ROI calculator](docs/screenshots/roi.png)

## The problem

Keeping a customer is far cheaper than acquiring one, so the highest-leverage retention move is to rank who's about to leave and act before they do. This project predicts churn on the **IBM Telco** dataset (7,043 customers, **26.5%** churn) and converts each prediction into a risk tier and an expected dollar return.

## Key findings (EDA)

From the 7,043-customer dataset (26.5% overall churn):

| Driver | Churn rate | Contrast |
|---|---|---|
| Month-to-month contract | **42.7%** | vs 2.8% on two-year contracts |
| First-year tenure (0–12 mo) | **47.4%** | vs 9.5% after 4+ years |
| Electronic-check payment | **45.3%** | ~3× automatic-payment customers (~16%) |
| Fiber-optic internet | **41.9%** | vs 7.4% with no internet service |
| No tech support | **41.6%** | vs 15.2% with tech support |

Churners also pay more on average (**$74/mo** vs **$61/mo**). The story is consistent: new, month-to-month, higher-paying customers without "sticky" support services are the flight risk.

## Results

5-fold cross-validated ROC-AUC on the real data:

| Model | ROC-AUC | Family |
|---|---|---|
| AdaBoost | 0.834 | boosting (SAMME) |
| Random forest | 0.830 | bagging |
| Logistic regression | 0.756 | linear baseline |

The **random forest is the champion at 0.843 ROC-AUC** on the held-out test set, against a **0.719** majority-class baseline (recall 47% at the default threshold). Bagging and boosting come out essentially tied — a clean illustration that on well-behaved tabular data the *framing* matters more than chasing a fancier model.

**Why ROC-AUC?** It's threshold-independent and isn't fooled by the 73/27 class imbalance the way accuracy is — a "predict everyone stays" model already scores ~72%. Models are chosen by AUC, then the operating threshold is set on a cost basis (below).

## Business impact — the retention-ROI calculator

The dashboard turns scores into dollars. Given the cost of a retention offer, the value of a saved customer, and the offer's expected save rate, it computes — on held-out data — how many customers to target, expected churners retained, net value (revenue saved − campaign cost), and ROI, then **sweeps the threshold to find the value-maximizing operating point**. So the model's output is a prioritized call list with an expected dollar return, not just a probability. The save rate and customer value are business inputs, not hard-coded constants.

## How it works

```
clean → engineer features → 5-fold CV grid search → Platt-calibrate winner → evaluate → serve
```

- **One pipeline, no skew** — the same `DataLoader` encodes features for training and serving, so there's no train/serve drift. Numeric scaling is fit on training data only.
- **Engineered features** — e.g. `numAddons` (count of add-on services) and `avgMonthlySpend` (lifetime average), computed in one place.
- **Calibrated probabilities** — Platt scaling, so a displayed "70%" really means ~70% churn; risk tiers (HIGH / MEDIUM / LOW) turn that into an operations queue.
- **Three delivery surfaces** — a CLI, a REST API (`/metrics`, `/predict`, `/explain`, `/predict/batch`, `/eval`), and the web dashboard.
- **Engineering** — JUnit 5 tests (including a guard that fails the build if any model's AUC collapses), GitHub Actions CI that fetches the dataset and runs the suite, and a Dockerfile.

Code is split by concern into `data` / `model` / `scoring` / `cli` / `api` packages, one responsibility per class. See [`java/README.md`](java/README.md) for the full layout and design notes.

## Run it

**Docker** (builds, fetches the real data, trains, and serves):

```bash
cd java
docker build -t telco-churn .
docker run -p 8080:8080 telco-churn      # open http://localhost:8080
```

**Local (Maven):**

```bash
cd java
bash scripts/fetch_data.sh                # pull the real 7,043-row dataset
mvn -q clean package                      # compile + test + fat jar
java -jar target/telco-churn-java.jar train   # train on real data
java -jar target/telco-churn-java.jar serve   # dashboard at http://localhost:8080
```

## Tech stack

Java 25 · Tribuo 4.3.1 · Javalin · Jackson · Maven · JUnit 5 · GitHub Actions · Docker

---

*Dataset: IBM sample "Telco Customer Churn" (7,043 customers). Built as a portfolio project demonstrating end-to-end ML plus production engineering on the JVM.*
