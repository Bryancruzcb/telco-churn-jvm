package com.example.churn.api;

import com.example.churn.App;
import com.example.churn.cli.TrainRunner;
import com.example.churn.scoring.ChurnScorer;
import com.example.churn.scoring.RiskTier;
import io.javalin.Javalin;
import io.javalin.http.staticfiles.Location;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * REST API + web UI around the churn model (Javalin).
 *
 * <p>Routes:
 * <ul>
 *   <li>{@code GET  /}              — the web UI (dashboard, single scorer, batch scorer)</li>
 *   <li>{@code GET  /health}        — liveness check</li>
 *   <li>{@code GET  /metrics}       — the training results from {@code reports/metrics.json}</li>
 *   <li>{@code POST /predict}       — score one customer (JSON in, probability + risk out)</li>
 *   <li>{@code POST /predict/batch} — score a whole CSV (CSV in, per-row results + summary out)</li>
 * </ul>
 *
 * <p>If no trained model exists yet, {@code serve} trains one first (generating a
 * synthetic dataset if needed) so the dashboard always has something to show —
 * this is what makes "just run the web UI" work on a fresh checkout / in VSCode.
 */
public final class ApiServer {

    // Per-prediction explanation. We measure each feature's contribution by
    // "occlusion": re-score the customer with that one feature reset to a low-risk
    // reference value, and report how much the real value moved the probability.
    // Model-agnostic (works for whichever model is champion) and reuses the batch
    // scorer, so the whole explanation is one extra scoring pass.
    private static final Map<String, String> EXPLAIN_LABELS = new LinkedHashMap<>();
    private static final Map<String, Object> REFERENCE = new LinkedHashMap<>();

    private static void explainable(String field, String label, Object reference) {
        EXPLAIN_LABELS.put(field, label);
        REFERENCE.put(field, reference);
    }

    static {
        explainable("Contract", "Contract", "Two year");
        explainable("tenure", "Tenure", 48);
        explainable("InternetService", "Internet service", "DSL");
        explainable("MonthlyCharges", "Monthly charges", 35.0);
        explainable("PaymentMethod", "Payment method", "Bank transfer (automatic)");
        explainable("TechSupport", "Tech support", "Yes");
        explainable("OnlineSecurity", "Online security", "Yes");
        explainable("PaperlessBilling", "Paperless billing", "No");
        explainable("Dependents", "Dependents", "Yes");
        explainable("Partner", "Partner", "Yes");
        explainable("SeniorCitizen", "Senior citizen", 0);
    }

    public static void start(String[] args) throws Exception {
        Path modelPath = Paths.get(App.arg(args, "--model", "models/churn_model.ser"));
        Path metricsPath = Paths.get(App.arg(args, "--metrics", "reports/metrics.json"));
        boolean metricsOverridden = App.arg(args, "--metrics", null) != null;
        String dataArg = App.arg(args, "--data", null);
        // Default 8080. (Avoid 7000/5000 — macOS Control Center's AirPlay Receiver
        // binds those, which would fail with "Address already in use".)
        int port = Integer.parseInt(System.getenv().getOrDefault("PORT", "8080"));

        if (!Files.exists(modelPath)) {
            System.out.println("No trained model at " + modelPath
                    + " — training one now so the dashboard has data (first run)…");
            Path outDir = outDirFor(modelPath);
            List<String> trainArgs = new ArrayList<>();
            if (dataArg != null) {
                trainArgs.add("--data");
                trainArgs.add(dataArg);
            }
            trainArgs.add("--out");
            trainArgs.add(outDir.toString());
            TrainRunner.run(trainArgs.toArray(new String[0]), false);
            if (!metricsOverridden) {
                metricsPath = outDir.resolve("reports").resolve("metrics.json");
            }
            System.out.println();
        }

        ChurnScorer scorer = ChurnScorer.fromFile(modelPath);
        Path metrics = metricsPath; // effectively final for the lambda below

        // Serve the web UI. BUILD NOTE: Javalin 5 static-files API —
        // config.staticFiles.add(dir, Location).
        Javalin app = Javalin.create(config -> {
            // Dev convenience: when the source resources are on disk (running from the
            // project rather than a packaged jar), serve them directly so edits to
            // index.html appear on a browser refresh with no rebuild. The classpath
            // copy below is the fallback used when running the fat jar.
            Path devDir = Paths.get("src/main/resources/public");
            if (Files.isDirectory(devDir)) {
                config.staticFiles.add(devDir.toString(), Location.EXTERNAL);
            }
            config.staticFiles.add("/public", Location.CLASSPATH);
        }).start(port);

        String url = "http://localhost:" + port;
        System.out.println("Churn dashboard + API at " + url + "  (press Ctrl+C to stop)");
        openBrowser(url);

        app.get("/health", ctx -> ctx.result("ok"));

        // Training results for the dashboard.
        app.get("/metrics", ctx -> {
            if (Files.exists(metrics)) {
                ctx.contentType("application/json").result(Files.readString(metrics));
            } else {
                ctx.status(404).json(Map.of(
                        "error", "No metrics yet — run `train` (or restart `serve`) to generate them."));
            }
        });

        // Score one customer.
        app.post("/predict", ctx -> {
            @SuppressWarnings("unchecked")
            Map<String, Object> body = ctx.bodyAsClass(Map.class);
            Map<String, Object> customer = ChurnScorer.defaultCustomer();
            if (body != null) {
                customer.putAll(body);
            }
            double probability = scorer.score(customer);
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("churn_probability", probability);
            response.put("risk", RiskTier.classify(probability).name());
            ctx.json(response);
        });

        // Explain one prediction: per-feature contribution vs a low-risk reference.
        app.post("/explain", ctx -> {
            @SuppressWarnings("unchecked")
            Map<String, Object> body = ctx.bodyAsClass(Map.class);
            Map<String, Object> base = ChurnScorer.defaultCustomer();
            if (body != null) {
                base.putAll(body);
            }

            List<String> feats = new ArrayList<>(EXPLAIN_LABELS.keySet());
            List<Map<String, Object>> probe = new ArrayList<>();
            probe.add(base); // index 0 = the customer exactly as entered
            for (String f : feats) {
                Map<String, Object> perturbed = new LinkedHashMap<>(base);
                perturbed.put(f, REFERENCE.get(f));
                probe.add(perturbed);
            }
            List<Double> probs = scorer.scoreAll(probe);
            double baseProb = probs.get(0);

            List<Map<String, Object>> drivers = new ArrayList<>();
            for (int i = 0; i < feats.size(); i++) {
                String f = feats.get(i);
                double delta = baseProb - probs.get(i + 1); // real value vs reference
                Map<String, Object> d = new LinkedHashMap<>();
                d.put("feature", f);
                d.put("label", EXPLAIN_LABELS.get(f));
                d.put("value", base.get(f));
                d.put("delta", round(delta));
                drivers.add(d);
            }
            drivers.sort((a, b) -> Double.compare(
                    Math.abs(((Number) b.get("delta")).doubleValue()),
                    Math.abs(((Number) a.get("delta")).doubleValue())));

            Map<String, Object> resp = new LinkedHashMap<>();
            resp.put("churn_probability", baseProb);
            resp.put("risk", RiskTier.classify(baseProb).name());
            resp.put("drivers", drivers);
            ctx.json(resp);
        });

        // Held-out test-set scores (probability + actual) for the threshold / ROC / PR views.
        app.get("/eval", ctx -> {
            Path csv = Paths.get(App.arg(args, "--data", "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"));
            if (!Files.exists(csv)) {
                ctx.status(404).json(Map.of("error", "No data file to evaluate against."));
                return;
            }
            List<double[]> scores = scorer.testSetScores(csv, 0.8, 42L);
            List<Double> p = new ArrayList<>(scores.size());
            List<Integer> y = new ArrayList<>(scores.size());
            for (double[] s : scores) {
                p.add(round(s[0]));
                y.add((int) s[1]);
            }
            Map<String, Object> resp = new LinkedHashMap<>();
            resp.put("n", scores.size());
            resp.put("p", p);
            resp.put("y", y);
            ctx.json(resp);
        });

        // Score a whole CSV at once.
        app.post("/predict/batch", ctx -> {
            String csv = ctx.body();
            if (csv == null || csv.isBlank()) {
                ctx.status(400).json(Map.of("error", "Empty request — POST CSV text."));
                return;
            }
            ctx.json(scoreCsv(csv, scorer));
        });
    }

    /** Where {@link TrainRunner} should write so its model lands exactly at {@code modelPath}. */
    private static Path outDirFor(Path modelPath) {
        Path models = modelPath.getParent();                 // e.g. .../models
        if (models != null && models.getParent() != null) {
            return models.getParent();                       // e.g. ...
        }
        return Paths.get(".");
    }

    /** Parse CSV text, score every data row, and build the batch response. */
    private static Map<String, Object> scoreCsv(String csv, ChurnScorer scorer) throws Exception {
        List<String[]> rows = parseCsv(csv);
        if (rows.isEmpty()) {
            return Map.of("count", 0, "rows", List.of(),
                    "summary", riskSummary(0, 0, 0));
        }
        String[] header = rows.get(0);
        int idIdx = indexOf(header, "customerID");
        int actualIdx = indexOf(header, "Churn");

        int maxRows = 10_000; // keep responses bounded
        boolean truncated = rows.size() - 1 > maxRows;
        int lastRow = truncated ? maxRows + 1 : rows.size();

        List<Map<String, Object>> customers = new ArrayList<>();
        List<String> ids = new ArrayList<>();
        List<String> actuals = new ArrayList<>();
        for (int r = 1; r < lastRow; r++) {
            String[] cells = rows.get(r);
            Map<String, Object> customer = ChurnScorer.defaultCustomer();
            for (int c = 0; c < header.length && c < cells.length; c++) {
                String value = cells[c] == null ? "" : cells[c].trim();
                if (!value.isEmpty()) {
                    customer.put(header[c], value); // blanks fall back to the default
                }
            }
            customers.add(customer);
            ids.add(idIdx >= 0 && idIdx < cells.length ? cells[idIdx].trim() : "row " + r);
            actuals.add(actualIdx >= 0 && actualIdx < cells.length ? cells[actualIdx].trim() : null);
        }

        List<Double> probabilities = scorer.scoreAll(customers);

        int high = 0;
        int medium = 0;
        int low = 0;
        List<Map<String, Object>> out = new ArrayList<>();
        for (int i = 0; i < customers.size(); i++) {
            Map<String, Object> customer = customers.get(i);
            double p = probabilities.get(i);
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("id", ids.get(i));
            row.put("tenure", customer.get("tenure"));
            row.put("contract", customer.get("Contract"));
            row.put("monthlyCharges", customer.get("MonthlyCharges"));
            if (actuals.get(i) != null && !actuals.get(i).isEmpty()) {
                row.put("actual", actuals.get(i));
            }
            if (Double.isNaN(p)) {
                row.put("probability", null);
                row.put("risk", "ERROR");
            } else {
                row.put("probability", round(p));
                RiskTier tier = RiskTier.classify(p);
                row.put("risk", tier.name());
                switch (tier) {
                    case HIGH:
                        high++;
                        break;
                    case MEDIUM:
                        medium++;
                        break;
                    default:
                        low++;
                        break;
                }
            }
            out.add(row);
        }

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("count", out.size());
        response.put("truncated", truncated);
        response.put("summary", riskSummary(high, medium, low));
        response.put("rows", out);
        return response;
    }

    private static Map<String, Object> riskSummary(int high, int medium, int low) {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("high", high);
        s.put("medium", medium);
        s.put("low", low);
        return s;
    }

    private static int indexOf(String[] header, String name) {
        for (int i = 0; i < header.length; i++) {
            if (header[i] != null && header[i].trim().equalsIgnoreCase(name)) {
                return i;
            }
        }
        return -1;
    }

    private static double round(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }

    /** Minimal RFC-4180-ish CSV parser (handles quoted cells and "" escapes). */
    private static List<String[]> parseCsv(String csv) {
        List<String[]> rows = new ArrayList<>();
        String normalized = csv.replace("\r\n", "\n").replace('\r', '\n');
        // Strip a leading UTF-8 BOM if present (U+FEFF).
        if (!normalized.isEmpty() && normalized.charAt(0) == 0xFEFF) {
            normalized = normalized.substring(1);
        }
        for (String line : normalized.split("\n", -1)) {
            if (line.isEmpty()) {
                continue;
            }
            rows.add(parseLine(line));
        }
        return rows;
    }

    private static String[] parseLine(String line) {
        List<String> cells = new ArrayList<>();
        StringBuilder cell = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (inQuotes) {
                if (ch == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') {
                        cell.append('"');
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    cell.append(ch);
                }
            } else if (ch == '"') {
                inQuotes = true;
            } else if (ch == ',') {
                cells.add(cell.toString());
                cell.setLength(0);
            } else {
                cell.append(ch);
            }
        }
        cells.add(cell.toString());
        return cells.toArray(new String[0]);
    }

    /** Open the default browser at {@code url}; quietly no-op if it can't. */
    private static void openBrowser(String url) {
        try {
            if (java.awt.Desktop.isDesktopSupported()
                    && java.awt.Desktop.getDesktop()
                            .isSupported(java.awt.Desktop.Action.BROWSE)) {
                java.awt.Desktop.getDesktop().browse(java.net.URI.create(url));
                return;
            }
        } catch (Exception ignored) {
            // fall through to the OS command below
        }
        try {
            String os = System.getProperty("os.name", "").toLowerCase();
            String[] cmd;
            if (os.contains("mac")) {
                cmd = new String[]{"open", url};
            } else if (os.contains("win")) {
                cmd = new String[]{"rundll32", "url.dll,FileProtocolHandler", url};
            } else {
                cmd = new String[]{"xdg-open", url};
            }
            new ProcessBuilder(cmd).start();
        } catch (Exception ignored) {
            System.out.println("Open " + url + " in your browser.");
        }
    }

    private ApiServer() {
    }
}
