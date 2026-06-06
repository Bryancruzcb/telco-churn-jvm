# Telco Customer Churn Prediction — Java / Tribuo

End-to-end customer-churn prediction on the JVM using [Tribuo](https://tribuo.org) (Oracle's ML library). Train and compare models, evaluate with recall/ROC-AUC, and serve predictions via a CLI, a REST API, and a **web UI** with three views: a model-performance **dashboard**, a single-customer **scorer**, and **batch CSV scoring**. Code is split into small, single-responsibility classes organized by package.

> ⚠️ Written against Tribuo **4.3.1** but **not compiled in the authoring environment** (no JDK/Maven/network there). The only version-sensitive lines are flagged with `BUILD NOTE` comments — see **Build notes** below.

## Features

- **Three models** — logistic regression, random forest (bagging), AdaBoost (boosting) — chosen by a grid search scored with 5-fold cross-validation, with Platt-calibrated probabilities and engineered features.
- **Web dashboard** — model comparison, an *explainable* single-customer scorer (per-feature drivers), batch CSV scoring with click-through customer drill-downs and per-segment performance, an interactive threshold / ROC / PR / score-distribution view, and a **retention-ROI calculator** that turns scores into expected dollars and finds the value-maximising targeting threshold. Light/dark theme.
- **REST API** — `/metrics`, `/predict`, `/explain`, `/predict/batch`, `/eval`, documented at `/api.html` (OpenAPI/Swagger).
- **Engineering** — unit tests (JUnit 5), a GitHub Actions CI pipeline, and a Dockerfile.

## Run with Docker

```bash
docker build -t telco-churn .
docker run -p 8080:8080 telco-churn      # then open http://localhost:8080
```

## Tests

```bash
mvn test
```

## Package layout

```
com.example.churn
├── App                 entry point — parses args, dispatches train|predict|serve
├── data
│   ├── Schema          dataset column/label constants (single source of truth)
│   ├── DataLoader      CSV -> Tribuo datasets; encodes one customer for scoring
│   └── TrainTestData   immutable train/test pair
├── model
│   ├── ModelTrainer    builds the 3 trainers, trains, evaluates, picks best
│   ├── ModelResult     immutable per-model metrics
│   ├── TrainingOutcome immutable bundle (models + results + best)
│   ├── AucCalculator   pure ROC-AUC (Mann–Whitney); easy to unit-test
│   └── ModelStore      save / load the model
├── scoring
│   ├── ChurnScorer     score a customer (shared by CLI + API)
│   └── RiskTier        enum owning the HIGH/MEDIUM/LOW thresholds
├── cli
│   ├── TrainRunner     orchestrates `train`
│   └── PredictRunner   orchestrates `predict`
└── api
    └── ApiServer       Javalin: web UI + GET /metrics, POST /predict, POST /predict/batch, GET /health
```

Each class has one job; packages group by concern (data / model / scoring / cli / api).

## Run it — the web UI

```bash
mvn -q package                            # compile + fat jar (target/telco-churn-java.jar)
java -jar target/telco-churn-java.jar     # default command is `serve`
```

`serve` is the default, so that's all you need. On the first run it trains a model automatically (generating a synthetic dataset if `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` is missing), saves it, then opens **http://localhost:8080** in your browser. The page is served by the app itself — no CORS setup, nothing extra to run.

The UI has three tabs:

- **Model performance** — the dashboard. Best model, ROC-AUC, recall, baseline accuracy, the full model-comparison table, and the HIGH/MEDIUM/LOW risk breakdown on held-out customers. This is everything `train` used to print to the terminal.
- **Score a customer** — a styled form with an animated risk gauge for one customer.
- **Batch scoring** — upload a CSV (e.g. `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`), score every row at once, see a ranked results table and summary, and download the scores as CSV.

### Use the real dataset (recommended)

By default the app trains on a small **synthetic** sample so it runs with zero setup. For real, defensible numbers, pull the actual 7,043-row IBM Telco dataset and retrain:

```bash
bash scripts/fetch_data.sh                          # downloads + cleans data/WA_Fn-UseC_-Telco-Customer-Churn.csv
rm -f models/churn_model.ser && mvn -q clean compile exec:java   # retrain on it
```

The script imputes the ~11 blank `TotalCharges` values (tenure-0 customers) so every row parses.

### In VS Code

Pick the **“Churn Web UI (serve)”** run configuration (Run and Debug panel) — or just press the Run button on `App.java`, since the default command is now `serve`. Either way it auto-trains on first launch and opens the dashboard. The other configs (“Train churn model”, “Predict”) are there if you want them.

## CLI (optional)

```bash
java -jar target/telco-churn-java.jar train     # train + write reports/metrics.json (powers the dashboard)
java -jar target/telco-churn-java.jar predict --json '{"tenure":3,"Contract":"Month-to-month","InternetService":"Fiber optic"}'
java -jar target/telco-churn-java.jar gen        # write a synthetic sample dataset
```

## REST API

```bash
# the training results the dashboard renders
curl -s localhost:8080/metrics

# score one customer
curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' \
     -d '{"tenure":3,"MonthlyCharges":95.0,"Contract":"Month-to-month"}'
# {"churn_probability":0.81,"risk":"HIGH"}

# score a whole CSV
curl -s -X POST localhost:8080/predict/batch -H 'Content-Type: text/csv' \
     --data-binary @data/WA_Fn-UseC_-Telco-Customer-Churn.csv
# {"count":1500,"summary":{"high":...},"rows":[{"id":...,"probability":0.81,"risk":"HIGH"}, ...]}
```

## Design (OOP & FP, applied where they help)

- **Single responsibility / separation of concerns** — one class per job, grouped into `data`, `model`, `scoring`, `cli`, `api` packages.
- **Encapsulation** — `private final` fields; `DataLoader` hides its `RowProcessor`; constants live in one `Schema` class.
- **Immutable value types** — `TrainTestData`, `ModelResult`, `TrainingOutcome`, and `AucCalculator.ScoredPoint` are final-field carriers with no setters.
- **Pure functions** — `AucCalculator.rocAuc`, `RiskTier.classify`, `ModelTrainer.majorityStayFraction` are deterministic and side-effect-free (trivially testable).
- **DRY / type safety** — one `App.arg` helper instead of duplicated parse loops; `RiskTier` enum owns its thresholds instead of magic numbers.

Deliberately avoided (would be over-engineering here): interfaces/factories for the single data source, a DI framework, premature generics.

## Build notes (confirm on first compile)

1. `model/ModelTrainer.java` — the `CARTClassificationTrainer(...)` constructor (used with `fractionFeaturesInSplit = 0.5` to make the forest random). Confirm the arg order for your Tribuo version.
2. `data/DataLoader.java` — `new RowProcessor<>(responseProcessor, fieldProcessors)`; if your version only exposes the builder, switch to `RowProcessor.Builder`.
3. `XGBoostClassificationTrainer` needs the `tribuo-classification-xgboost` artifact (already in `pom.xml`), which pulls a native `xgboost4j` binary.

## Tech stack

Java 25 · Maven · Tribuo 4.3.1 · Javalin 5 · Jackson
