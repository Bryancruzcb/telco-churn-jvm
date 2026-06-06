# Telco Customer Churn — project bundle

Everything for the churn-prediction project in one place.

| Folder / file | What it is |
|---|---|
| `churn-prediction-project-plan.md` | The build plan: roadmap, dataset, résumé bullets, interview prep |
| `java/` | End-to-end churn project on the JVM (Tribuo) — split into packages (`data`, `model`, `scoring`, `cli`, `api`) with a CLI, a REST API, and a web UI that shows the model dashboard and scores customers one-at-a-time or in bulk |

## Where to start

Open `java/` and read its README. In short:

```bash
cd java
mvn -q package                              # compile + fat jar
java -jar target/telco-churn-java.jar serve # trains on first run, then opens the web UI
```

Then open **http://localhost:8080** for the dashboard (model metrics + risk breakdown), the single-customer scorer, and batch CSV scoring.

Running in VSCode? Pick the **“Churn Web UI (serve)”** run configuration — not the bare Run button — and the dashboard opens automatically.

The `java/` folder has its own README with full run instructions and design notes.
