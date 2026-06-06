# Customer Churn Prediction — Build Plan

An end-to-end project you can build in ~2–3 weeks (part-time) and put on your resume. This is the project the r/askdatascience thread recommended most: the two top comments both said recruiters asked about their churn project in *every* interview, and it's beginner-to-intermediate friendly. The goal isn't a fancy model — it's a clean, well-explained project that becomes a launchpad for technical and business questions in interviews.

---

## Why this project (straight from the thread)

- **Recruiters actually discuss it.** "I did a churn prediction project which got me a ton of interest from recruiters and which I was asked about in no joke every single interview." It works as a jumping-off point for questions like *random forest vs. XGBoost*, *recall vs. precision*, and business reasoning.
- **Business framing beats model complexity.** "Many entry-level roles value insights and communication over complex models." Treat it as a real business problem and explain the impact, not the leaderboard rank.
- **The bar is sklearn, not deep learning.** "Nothing remotely special or advanced, it was all just using sklearn but it was good enough."
- **Ship 3–5 strong projects with clear READMEs** and resume bullets that emphasize results and business value, not a tool list. This is project #1 of that set.

---

## The dataset

**Telco Customer Churn** (IBM sample dataset) — ~7,000 customers, one row each, with a `Churn` Yes/No column.

- Find it on Kaggle: search "Telco Customer Churn" (the `blastchar/telco-customer-churn` dataset, file `WA_Fn-UseC_-Telco-Customer-Churn.csv`).
- Columns include tenure, monthly charges, total charges, contract type, payment method, internet/phone services, and demographics.
- Why this one: it's the de-facto standard churn dataset, small enough to iterate fast, messy enough to show real cleaning (e.g., `TotalCharges` is stored as text with blanks), and it maps cleanly onto a telecom business story — which is exactly the framing the thread's interviewers probed.

**Stretch option:** once it works, repeat the pipeline on a second dataset (bank churn, or a SaaS subscription dataset) to show you can generalize. Optional, not required.

---

## Tech stack

| Layer | Tools | Notes |
|---|---|---|
| Language | Python 3.10+ | |
| Data | pandas, numpy | cleaning + wrangling |
| Viz | matplotlib, seaborn | EDA charts for the README |
| Modeling | scikit-learn | logistic regression, random forest |
| Boosting | xgboost (or sklearn's `HistGradientBoosting`) | the "advanced" model to compare |
| Notebook | Jupyter | exploration |
| Deployment (optional) | Streamlit | turns it into a clickable demo |
| Version control | Git + GitHub | the deliverable recruiters see |

Keep it to this. Don't add deep learning — it doesn't help here and the thread is explicit about that.

---

## Phase-by-phase build

### Phase 0 — Setup (Day 1)
- Create a GitHub repo `telco-churn-prediction`.
- Set up a virtual environment, `pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter streamlit`.
- Add a `requirements.txt` and a stub `README.md`.
- Folder structure:
  ```
  telco-churn-prediction/
  ├── data/                # raw csv (gitignore large files)
  ├── notebooks/           # 01_eda.ipynb, 02_modeling.ipynb
  ├── src/                 # reusable .py functions
  ├── app/                 # streamlit app (optional)
  ├── reports/figures/     # saved charts for the README
  ├── requirements.txt
  └── README.md
  ```

### Phase 1 — EDA (Days 2–4)
Goal: understand who churns and why, and generate 4–5 charts you'll show off.
- Load the data; check shape, dtypes, missing values.
- Fix `TotalCharges`: it's an object/string with blank entries for brand-new customers — convert to numeric and decide how to handle the blanks (they correspond to tenure = 0).
- Compute the **overall churn rate** (~26%) — this is your baseline and your "imbalanced classes" talking point.
- Explore churn vs. key drivers: contract type (month-to-month churns hard), tenure (new customers churn more), monthly charges, payment method, internet service type.
- Save the best 4–5 charts to `reports/figures/`. These go in the README.

**Deliverable:** `01_eda.ipynb` with a short written summary of 3–4 findings ("Month-to-month customers churn at X% vs Y% for two-year contracts").

### Phase 2 — Cleaning & feature engineering (Days 4–6)
- Handle the `TotalCharges` blanks.
- Encode categoricals (one-hot for nominal like `PaymentMethod`; binary map for Yes/No columns).
- Scale numeric features (`StandardScaler`) — needed for logistic regression.
- Optional engineered features: tenure buckets, `charges_per_tenure`, count of add-on services. Engineered features are a great thing to be able to explain in an interview.
- Do a proper **train/test split** (stratified on `Churn`, e.g., 80/20). Set a `random_state`.

### Phase 3 — Modeling (Days 6–9)
Build three models, simplest first, so you can talk about the progression:
1. **Logistic regression** — your interpretable baseline. Pull out the coefficients to say which factors push churn up/down.
2. **Random forest** — handles non-linearities, gives feature importances.
3. **XGBoost** (or gradient boosting) — your top-end model. Now you can answer "RF vs XGBoost" from experience.

For each: fit, predict, and record metrics. Then do light hyperparameter tuning (`GridSearchCV` or `RandomizedSearchCV`) on your best one.

**Handle class imbalance** — a key talking point. Try `class_weight='balanced'` (LogReg/RF) or `scale_pos_weight` (XGBoost), and compare. Don't just optimize accuracy; 74% accuracy is the do-nothing baseline.

### Phase 4 — Evaluation & business interpretation (Days 9–11)
This is the part that gets you hired. Don't stop at accuracy.
- Report **precision, recall, F1, and ROC-AUC**, plus a **confusion matrix**.
- Argue which metric matters: in churn you usually prioritize **recall** — missing a customer who's about to leave (false negative) costs a lost customer; a false positive just means a retention offer to someone who'd have stayed. Tie it to cost.
- Plot the **ROC curve** and a **precision-recall curve**.
- Show **feature importance** / coefficients and translate to plain English: "Customers on month-to-month contracts with high monthly charges and short tenure are the highest churn risk."
- Write a short **"so what"**: e.g., "The model flags the top 20% riskiest customers, capturing ~X% of actual churners — a targeted retention campaign on this group is far cheaper than blanket discounts."

### Phase 5 — Deployment (Days 11–13, optional but high-impact)
- Build a small **Streamlit app**: input a customer's attributes → output churn probability + risk tier.
- Save your trained model with `joblib`; load it in the app.
- Deploy free on **Streamlit Community Cloud** and put the live link at the top of your README. A clickable demo makes you stand out and lets you say "end-to-end ... → deployment" honestly.

### Phase 6 — Package it (Days 13–14)
- Write the README (structure below).
- Clean notebooks so they run top-to-bottom.
- Move reusable code into `src/` functions (shows you can write more than notebook cells).
- Final commit, tidy commit history.

---

## GitHub README structure

Recruiters skim the README first. Make it do the talking:

1. **Title + one-line pitch** — "Predicting telecom customer churn with 0.84 ROC-AUC and a deployed risk-scoring app."
2. **Live demo link** (if you built the Streamlit app) + a screenshot/GIF.
3. **Problem statement** — what churn costs a business, why prediction helps.
4. **Dataset** — source, size, target.
5. **Key findings** — your 3–4 EDA insights with 2–3 embedded charts.
6. **Approach** — pipeline diagram or bullet list: cleaning → features → models → evaluation.
7. **Results** — a metrics table (model × precision/recall/F1/AUC) and the confusion matrix.
8. **Business impact** — the "so what" paragraph.
9. **How to run** — clone, install, run commands.
10. **Tech stack** — short list.

Keep prose tight; let charts and the results table carry it.

---

## Resume bullets (edit the numbers to your real results)

- Built an end-to-end customer churn prediction pipeline (Python, pandas, scikit-learn, XGBoost) on 7K telecom customers, achieving **0.84 ROC-AUC** and **78% recall** on churners.
- Engineered features and handled class imbalance to lift recall over an accuracy-only baseline, prioritizing catching at-risk customers to minimize revenue loss.
- Translated model outputs into a targeted retention recommendation flagging the top 20% highest-risk customers, and **deployed an interactive Streamlit risk-scoring app**.

Notice each bullet leads with action + result + business value — not a tool list. That's the thread's #1 presentation tip.

---

## Interview prep — questions this project invites

The thread named these almost verbatim. Be ready to answer all of them:

**Technical**
- *Random forest vs. XGBoost — what's the difference?* (bagging vs. boosting; how each builds trees; why boosting often wins on tabular data but can overfit.)
- *Which evaluation metric did you prioritize, and why?* (recall for churn — explain the false-negative cost.)
- *Is recall or precision more important in churn prediction?* (usually recall, but tie it to the cost of a retention offer vs. a lost customer.)
- *How did you handle class imbalance?* (class weights / `scale_pos_weight`; why not just accuracy.)
- *Why those features? How did you encode them?*
- *How did you prevent data leakage / overfitting?* (fit scalers on train only; cross-validation; held-out test set.)

**Business (the kind that actually separates candidates)**
- *"If your model shows customers acquired in-store retain better than online, should the company focus on in-store?"* → Not necessarily — correlation isn't causation, and you must weigh the **cost** of maintaining stores vs. online acquisition, plus confounders (in-store customers may differ demographically). This exact question came up in the thread.
- *What would you do with these predictions?* (rank customers, target retention offers, A/B test the intervention.)
- *What's the cost of a wrong prediction in each direction?*

Practice saying each answer out loud. The model is just the launchpad — the conversation is what lands the offer.

---

## Definition of done

- [ ] Repo with clean structure and a strong README (live demo link if deployed)
- [ ] EDA notebook with 4–5 saved charts and written findings
- [ ] 3 models compared in a metrics table, imbalance handled
- [ ] Evaluation centered on recall/AUC with business interpretation
- [ ] (Optional) deployed Streamlit app
- [ ] 3 polished resume bullets
- [ ] You can answer every interview question above out loud

---

## After this one

The thread says ship **3–5** projects. Strong, distinct follow-ups that reuse these skills:
- **Sales / revenue analysis with a SQL + dashboard** (Tableau/Power BI) — many entry roles weight insights & communication over modeling.
- **Credit risk model** (logistic regression classification) — one commenter landed a credit-risk internship with exactly this.
- A **StrataScratch / Kaggle problem treated as a real business case**, with a clear write-up of your reasoning rather than a leaderboard chase.
