package com.example.churn.cli;

import com.example.churn.App;
import com.example.churn.data.DataLoader;
import com.example.churn.data.SampleData;
import com.example.churn.data.Schema;
import com.example.churn.data.TrainTestData;
import com.example.churn.model.Analysis;
import com.example.churn.model.AucCalculator;
import com.example.churn.model.CvResult;
import com.example.churn.model.ModelResult;
import com.example.churn.model.ModelStore;
import com.example.churn.model.ModelTrainer;
import com.example.churn.model.PlattCalibrator;
import com.example.churn.model.TrainingOutcome;
import com.example.churn.scoring.RiskTier;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.tribuo.Dataset;
import org.tribuo.Example;
import org.tribuo.Model;
import org.tribuo.classification.Label;
import org.tribuo.dataset.DatasetView;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Orchestrates the `train` command: load, train, report, save.
 *
 * <p>The full per-model breakdown, baseline, and risk distribution are written to
 * {@code reports/metrics.json} and rendered by the web dashboard (run {@code serve}).
 * The terminal output is kept intentionally short — the UI is the place to read
 * the detail.
 */
public final class TrainRunner {

    /** Plain {@code train} command — prints a "next steps" hint at the end. */
    public static void run(String[] args) throws Exception {
        run(args, true);
    }

    /**
     * @param showNextSteps when {@code true}, prints a hint to launch the dashboard.
     *                      {@code serve} passes {@code false} (it is already serving).
     */
    public static void run(String[] args, boolean showNextSteps) throws Exception {
        String dataPath = App.arg(args, "--data", "data/WA_Fn-UseC_-Telco-Customer-Churn.csv");
        String outDir = App.arg(args, "--out", ".");

        Path csv = Paths.get(dataPath);
        if (!Files.exists(csv)) {
            System.out.println("No data file at " + csv + " — generating a synthetic sample dataset…");
            SampleData.generate(csv);
        }

        DataLoader loader = new DataLoader();
        TrainTestData full = loader.trainTestSplit(csv, 0.8, 42L);

        // 3-way split: carve a calibration slice out of TRAIN so Platt scaling is fit
        // on data the champion never trained on — and never on the test set we report
        // metrics against. (train-core trains, validation calibrates, test reports.)
        int[] perm = shuffledIndices(full.train().size(), 1234L);
        int valSize = Math.max(2, Math.round(full.train().size() * 0.15f));
        DatasetView<Label> validation =
                new DatasetView<>(full.train(), Arrays.copyOfRange(perm, 0, valSize), "calibration");
        DatasetView<Label> trainCore =
                new DatasetView<>(full.train(), Arrays.copyOfRange(perm, valSize, perm.length), "train-core");
        TrainTestData data = new TrainTestData(trainCore, full.test());
        double baselineAccuracy = ModelTrainer.majorityStayFraction(data.test());

        ModelTrainer trainer = new ModelTrainer();

        System.out.println("Tuning hyperparameters with 5-fold cross-validation (the slow part)…");
        ModelTrainer.TuningResult tuning = trainer.tune(loader, csv, 5, 0.8);

        TrainingOutcome outcome = trainer.trainAndEvaluate(data, tuning.bestFactories);
        int[] risk = riskCounts(outcome.bestModel(), data);
        List<Map<String, Object>> fairness = Analysis.fairness(outcome.bestModel(), data.test());
        List<Map<String, Object>> importance = Analysis.featureImportance(outcome.bestModel(), 12);

        Path modelPath = Paths.get(outDir, "models", "churn_model.ser");
        ModelStore.save(outcome.bestModel(), modelPath);
        writeCalibration(outcome.bestModel(), validation, Paths.get(outDir, "models", "calibration.txt"));

        Path metricsPath = Paths.get(outDir, "reports", "metrics.json");
        writeMetrics(outcome, baselineAccuracy, risk, data, csv, tuning.winners, fairness, importance, metricsPath);

        printSummary(outcome, baselineAccuracy, risk, data, modelPath, metricsPath, showNextSteps);
        printChosen(tuning);
    }

    /** Report which config won each family (best CV ROC-AUC). */
    private static void printChosen(ModelTrainer.TuningResult tuning) {
        System.out.println("\nChosen configs (best CV ROC-AUC per model):");
        for (CvResult c : tuning.winners) {
            if (c.folds == 0) {
                System.out.printf("  %-26s (skipped)%n", c.name);
            } else {
                System.out.printf("  %-26s %.3f ± %.3f%n", c.name, c.aucMean, c.aucStd);
            }
        }
    }

    /** Count how many held-out customers the best model puts in each risk band. */
    private static int[] riskCounts(Model<Label> best, TrainTestData data) {
        int high = 0;
        int medium = 0;
        int low = 0;
        for (Example<Label> ex : data.test()) {
            double p = AucCalculator.churnScore(best.predict(ex).getOutputScores());
            switch (RiskTier.classify(p)) {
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
        return new int[]{high, medium, low};
    }

    /** Short terminal wrap-up. The full detail lives in the dashboard. */
    private static void printSummary(TrainingOutcome outcome, double baselineAccuracy,
                                     int[] risk, TrainTestData data,
                                     Path modelPath, Path metricsPath, boolean showNextSteps) {
        ModelResult best = outcome.results.stream()
                .filter(r -> r.name.equals(outcome.bestName))
                .findFirst().orElse(outcome.results.get(0));

        System.out.printf("Trained on %d customers, tested on %d.%n",
                data.train().size(), data.test().size());
        System.out.printf("Best model: %s  (recall %.0f%%, ROC-AUC %.3f; baseline accuracy %.3f).%n",
                outcome.bestName, best.recall * 100.0, best.rocAuc, baselineAccuracy);
        System.out.printf("It flags %d of %d held-out customers as HIGH risk, %d medium, %d low.%n",
                risk[0], risk[0] + risk[1] + risk[2], risk[1], risk[2]);
        System.out.println("Saved model   -> " + modelPath);
        System.out.println("Saved metrics -> " + metricsPath);
        if (showNextSteps) {
            System.out.println();
            System.out.println("See the full model comparison and risk breakdown in the dashboard:");
            System.out.println("  java -jar target/telco-churn-java.jar serve   →   http://localhost:8080");
        }
    }

    private static void writeMetrics(TrainingOutcome outcome, double baselineAccuracy,
                                     int[] risk, TrainTestData data, Path csv,
                                     List<CvResult> cv, List<Map<String, Object>> fairness,
                                     List<Map<String, Object>> importance, Path path) throws Exception {
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        List<Map<String, Object>> results = new ArrayList<>();
        for (ModelResult r : outcome.results) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("model", r.name);
            m.put("precision", round(r.precision));
            m.put("recall", round(r.recall));
            m.put("f1", round(r.f1));
            m.put("roc_auc", round(r.rocAuc));
            m.put("pr_auc", round(r.prAuc));
            results.add(m);
        }

        Map<String, Object> riskDist = new LinkedHashMap<>();
        riskDist.put("high", risk[0]);
        riskDist.put("medium", risk[1]);
        riskDist.put("low", risk[2]);
        riskDist.put("total", risk[0] + risk[1] + risk[2]);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("generated_at", Instant.now().toString());
        root.put("data_file", csv.toString());
        root.put("train_size", data.train().size());
        root.put("test_size", data.test().size());
        root.put("baseline_accuracy", round(baselineAccuracy));
        root.put("best_model", outcome.bestName);
        root.put("results", results);
        root.put("risk_distribution", riskDist);

        List<Map<String, Object>> cvList = new ArrayList<>();
        for (CvResult c : cv) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("model", c.name);
            m.put("auc_mean", Double.isNaN(c.aucMean) ? null : round(c.aucMean));
            m.put("auc_std", Double.isNaN(c.aucStd) ? null : round(c.aucStd));
            m.put("recall_mean", Double.isNaN(c.recallMean) ? null : round(c.recallMean));
            m.put("folds", c.folds);
            cvList.add(m);
        }
        root.put("cross_validation", cvList);
        root.put("fairness", fairness);
        root.put("feature_importance", importance);

        new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(path.toFile(), root);
    }

    private static double round(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }

    /** Fit Platt scaling on the held-out test set and persist it next to the model. */
    private static void writeCalibration(Model<Label> model, Dataset<Label> calibrationSet, Path path) throws Exception {
        List<double[]> scoreLabels = new ArrayList<>();
        for (Example<Label> ex : calibrationSet) {
            double p = AucCalculator.churnScore(model.predict(ex).getOutputScores());
            double y = Schema.isChurn(ex.getOutput().getLabel()) ? 1.0 : 0.0;
            scoreLabels.add(new double[]{p, y});
        }
        PlattCalibrator cal = PlattCalibrator.fit(scoreLabels);
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Files.writeString(path, cal.a + " " + cal.b + System.lineSeparator());
        System.out.printf("Calibrated probabilities (Platt a=%.3f, b=%.3f) -> %s%n", cal.a, cal.b, path);
    }

    /** A deterministic shuffle of [0, n) used to split a dataset by index. */
    private static int[] shuffledIndices(int n, long seed) {
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) {
            idx[i] = i;
        }
        java.util.Random rng = new java.util.Random(seed);
        for (int i = n - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = idx[i];
            idx[i] = idx[j];
            idx[j] = t;
        }
        return idx;
    }

    private TrainRunner() {
    }
}
