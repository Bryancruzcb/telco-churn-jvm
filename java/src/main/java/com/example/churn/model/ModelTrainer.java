package com.example.churn.model;

import com.example.churn.data.DataLoader;
import com.example.churn.data.Schema;
import com.example.churn.data.TrainTestData;
import org.tribuo.Dataset;
import org.tribuo.Example;
import org.tribuo.Model;
import org.tribuo.Trainer;
import org.tribuo.classification.Label;
import org.tribuo.classification.dtree.CARTClassificationTrainer;
import org.tribuo.classification.dtree.impurity.GiniIndex;
import org.tribuo.classification.ensemble.AdaBoostTrainer;
import org.tribuo.classification.ensemble.VotingCombiner;
import org.tribuo.classification.sgd.linear.LinearSGDTrainer;
import org.tribuo.classification.sgd.objectives.LogMulticlass;
import org.tribuo.math.optimisers.AdaGrad;
import org.tribuo.common.tree.RandomForestTrainer;
import org.tribuo.transform.TransformTrainer;
import org.tribuo.transform.Transformation;
import org.tribuo.transform.TransformationMap;
import org.tribuo.transform.transformations.MeanStdDevTransformation;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/**
 * Trains the models, evaluates each on the test set, and picks the best by
 * ROC-AUC.
 *
 * <p>Models: logistic regression (numeric columns standardised), a random forest
 * (bagging), and AdaBoost (boosting). XGBoost is intentionally left out — Tribuo
 * 4.3.1 bundles xgboost4j 1.6.2, which ships no Apple-Silicon native library, so it
 * can't load on M-series Macs; AdaBoost gives a pure-JVM boosting model in its place.
 *
 * <p>Hyperparameters are chosen by a small grid search scored with cross-validation
 * ({@link #tune}); the winning config per family is then trained on the main split.
 *
 * <p>Trainers are built lazily so a failure in one is skipped (with a message)
 * rather than aborting the whole run.
 */
public final class ModelTrainer {

    private static final long SEED = Trainer.DEFAULT_SEED;

    // ---- trainer builders (shared by the defaults and the grid search) ----

    /** Logistic regression with ONLY the numeric columns standardised (mean 0 / std 1). */
    private Supplier<Trainer<Label>> logisticTrainer() {
        return () -> {
            // Scaling every feature would hit the one-hot categoricals, which are
            // constant 1.0 within a row -> zero variance -> NaN.
            Map<String, List<Transformation>> perField = new HashMap<>();
            for (String f : Schema.NUMERIC_FIELDS) {
                perField.put(f, List.of(new MeanStdDevTransformation()));
            }
            TransformationMap scaling =
                    new TransformationMap(new ArrayList<Transformation>(), perField);
            // LogisticRegressionTrainer() is hardcoded to 5 epochs, which under-converges
            // here (~0.76 AUC, high variance). Same objective/optimiser, more epochs.
            return new TransformTrainer<>(
                    new LinearSGDTrainer(new LogMulticlass(), new AdaGrad(1.0, 0.1), 50, SEED),
                    scaling);
        };
    }

    /** Random forest: CART base learner with a random feature subsample (&lt;1 =&gt; forest). */
    private static Trainer<Label> randomForest(int numTrees, float fractionFeatures, float minChildWeight) {
        CARTClassificationTrainer tree = new CARTClassificationTrainer(
                Integer.MAX_VALUE, // maxDepth
                minChildWeight,
                0.0f,              // minImpurityDecrease
                fractionFeatures,
                false,             // useRandomSplitPoints
                new GiniIndex(),
                SEED);
        return new RandomForestTrainer<>(tree, new VotingCombiner(), numTrees);
    }

    /**
     * AdaBoost (SAMME): boost a shallow decision-tree weak learner (uses all features).
     * Each round re-weights the misclassified examples so the next tree focuses on the
     * hard cases; the final prediction is an accuracy-weighted vote. Pure-JVM (no native
     * library), so unlike XGBoost it runs anywhere — including Apple Silicon.
     */
    private static Trainer<Label> adaBoost(int weakDepth, int numMembers) {
        CARTClassificationTrainer weak = new CARTClassificationTrainer(
                weakDepth,         // maxDepth — shallow "weak" learner
                1e-5f,             // minChildWeight — AdaBoost normalises the example weights to
                                   // sum to 1.0, so the forest's 5.0 ("≈5 examples per leaf") makes
                                   // EVERY split impossible -> root-only stumps that all predict the
                                   // majority class (the 0.500-AUC bug). A tiny floor lets it split.
                0.0f,              // minImpurityDecrease
                1.0f,              // fractionFeaturesInSplit (1.0 => all features)
                false,             // useRandomSplitPoints
                new GiniIndex(),
                SEED);
        return new AdaBoostTrainer(weak, numMembers);
    }

    /** Default config per model family (used when not tuning). */
    private Map<String, Supplier<Trainer<Label>>> trainerFactories() {
        Map<String, Supplier<Trainer<Label>>> t = new LinkedHashMap<>();
        t.put("logistic_regression", logisticTrainer());
        t.put("random_forest", () -> randomForest(300, 0.5f, 5.0f));
        t.put("adaboost", () -> adaBoost(4, 200));
        return t;
    }

    /** Candidate configs for the grid search, named "family (param=value)". */
    private Map<String, Supplier<Trainer<Label>>> candidateFactories() {
        Map<String, Supplier<Trainer<Label>>> t = new LinkedHashMap<>();
        t.put("logistic_regression", logisticTrainer());
        t.put("random_forest (ff=0.3, leaf=2)", () -> randomForest(400, 0.3f, 2.0f));
        t.put("random_forest (ff=0.3, leaf=5)", () -> randomForest(400, 0.3f, 5.0f));
        t.put("random_forest (ff=0.5, leaf=5)", () -> randomForest(400, 0.5f, 5.0f));
        t.put("random_forest (ff=0.5, leaf=10)", () -> randomForest(400, 0.5f, 10.0f));
        t.put("adaboost (depth=3)", () -> adaBoost(3, 200));
        t.put("adaboost (depth=4)", () -> adaBoost(4, 200));
        return t;
    }

    // ---- training / evaluation ----

    /** Train + evaluate the default config per family. */
    public TrainingOutcome trainAndEvaluate(TrainTestData data) {
        return trainAndEvaluate(data, trainerFactories());
    }

    /** Train + evaluate the supplied configs (e.g. the tuned ones), best chosen by ROC-AUC. */
    public TrainingOutcome trainAndEvaluate(TrainTestData data,
                                            Map<String, Supplier<Trainer<Label>>> factories) {
        Map<String, Model<Label>> models = new LinkedHashMap<>();
        List<ModelResult> results = new ArrayList<>();

        for (Map.Entry<String, Supplier<Trainer<Label>>> e : factories.entrySet()) {
            String name = e.getKey();
            try {
                Trainer<Label> trainer = e.getValue().get();
                Model<Label> model = trainer.train(data.train());
                models.put(name, model);
                results.add(evaluate(name, model, data.test()));
            } catch (Exception | LinkageError ex) {
                System.out.println("  [skipped] " + name + " — "
                        + ex.getClass().getSimpleName() + ": " + ex.getMessage());
            }
        }

        if (results.isEmpty()) {
            throw new IllegalStateException("No models trained successfully.");
        }

        String best = results.stream()
                .filter(r -> !Double.isNaN(r.rocAuc))
                .max((a, b) -> Double.compare(a.rocAuc, b.rocAuc))
                .map(r -> r.name)
                .orElse(results.get(0).name);

        return new TrainingOutcome(models, results, best);
    }

    /**
     * Precision / recall / F1 for the churn ("Yes") class, computed directly from
     * predictions so we don't depend on Tribuo's metric-lookup API (which can throw
     * when a class is absent from a fold). ROC-AUC comes from {@link AucCalculator}.
     */
    private ModelResult evaluate(String name, Model<Label> model, Dataset<Label> test) {
        int tp = 0;
        int fp = 0;
        int fn = 0;
        for (Example<Label> ex : test) {
            boolean actualChurn = Schema.isChurn(ex.getOutput().getLabel());
            boolean predChurn =
                    Schema.isChurn(model.predict(ex).getOutput().getLabel());
            if (predChurn && actualChurn) {
                tp++;
            } else if (predChurn) {
                fp++;
            } else if (actualChurn) {
                fn++;
            }
        }
        double precision = (tp + fp) == 0 ? 0.0 : (double) tp / (tp + fp);
        double recall = (tp + fn) == 0 ? 0.0 : (double) tp / (tp + fn);
        double f1 = (precision + recall) == 0.0
                ? 0.0 : 2 * precision * recall / (precision + recall);
        double auc = AucCalculator.rocAuc(model, test);
        double prAuc = AucCalculator.prAuc(model, test);
        return new ModelResult(name, precision, recall, f1, auc, prAuc);
    }

    /** Fraction of the test set whose true label is "stay" — the do-nothing baseline. */
    public static double majorityStayFraction(Iterable<Example<Label>> test) {
        long stay = 0;
        long total = 0;
        for (Example<Label> ex : test) {
            if (Schema.isStay(ex.getOutput().getLabel())) {
                stay++;
            }
            total++;
        }
        return total == 0 ? 0.0 : (double) stay / total;
    }

    // ---- cross-validation & tuning ----

    /**
     * Repeated hold-out cross-validation (Monte-Carlo CV) of the default configs: for
     * each model take {@code folds} independent train/test splits with different seeds,
     * and report mean / std ROC-AUC plus mean recall.
     */
    public List<CvResult> crossValidate(DataLoader loader, Path csv, int folds, double trainFraction) {
        List<CvResult> out = new ArrayList<>();
        for (Map.Entry<String, Supplier<Trainer<Label>>> e : trainerFactories().entrySet()) {
            out.add(crossValidateOne(e.getKey(), e.getValue(), loader, csv, folds, trainFraction));
        }
        return out;
    }

    /**
     * Grid search: cross-validate every candidate config and keep the best per family
     * (by mean ROC-AUC). Prints each candidate's CV score as it goes so the long run
     * shows progress.
     */
    public TuningResult tune(DataLoader loader, Path csv, int folds, double trainFraction) {
        Map<String, Supplier<Trainer<Label>>> best = new LinkedHashMap<>();
        Map<String, CvResult> bestCv = new LinkedHashMap<>();
        List<CvResult> all = new ArrayList<>();

        for (Map.Entry<String, Supplier<Trainer<Label>>> e : candidateFactories().entrySet()) {
            String config = e.getKey();
            String family = config.contains(" (")
                    ? config.substring(0, config.indexOf(" (")) : config;

            CvResult cv = crossValidateOne(config, e.getValue(), loader, csv, folds, trainFraction);
            all.add(cv);
            System.out.printf("  %-26s %s%n", config, cv.folds == 0
                    ? "(skipped)" : String.format("AUC %.3f ± %.3f", cv.aucMean, cv.aucStd));

            CvResult current = bestCv.get(family);
            boolean better = current == null
                    || (!Double.isNaN(cv.aucMean)
                        && (Double.isNaN(current.aucMean) || cv.aucMean > current.aucMean));
            if (better) {
                bestCv.put(family, cv);
                best.put(family, e.getValue());
            }
        }
        return new TuningResult(best, new ArrayList<>(bestCv.values()), all);
    }

    /** Cross-validate one config across {@code folds} repeated hold-out splits. */
    private CvResult crossValidateOne(String name, Supplier<Trainer<Label>> factory,
                                      DataLoader loader, Path csv, int folds, double trainFraction) {
        List<Double> aucs = new ArrayList<>();
        List<Double> recalls = new ArrayList<>();
        for (int f = 0; f < folds; f++) {
            try {
                TrainTestData split = loader.trainTestSplit(csv, trainFraction, 100L + f);
                Model<Label> model = factory.get().train(split.train());
                ModelResult r = evaluate(name, model, split.test());
                if (!Double.isNaN(r.rocAuc)) {
                    aucs.add(r.rocAuc);
                    recalls.add(r.recall);
                }
            } catch (Exception | LinkageError ex) {
                // skip this fold; one failure shouldn't abort the whole CV
            }
        }
        return summarize(name, aucs, recalls);
    }

    private static CvResult summarize(String name, List<Double> aucs, List<Double> recalls) {
        int n = aucs.size();
        if (n == 0) {
            return new CvResult(name, Double.NaN, Double.NaN, Double.NaN, 0);
        }
        double aucMean = mean(aucs);
        double recallMean = mean(recalls);
        double var = 0.0;
        for (double a : aucs) {
            var += (a - aucMean) * (a - aucMean);
        }
        double std = n > 1 ? Math.sqrt(var / (n - 1)) : 0.0;
        return new CvResult(name, aucMean, std, recallMean, n);
    }

    private static double mean(List<Double> xs) {
        double s = 0.0;
        for (double x : xs) {
            s += x;
        }
        return s / xs.size();
    }

    /** Best config per family from the grid search, plus the CV detail for reporting. */
    public static final class TuningResult {
        public final Map<String, Supplier<Trainer<Label>>> bestFactories;
        public final List<CvResult> winners;
        public final List<CvResult> all;

        public TuningResult(Map<String, Supplier<Trainer<Label>>> bestFactories,
                            List<CvResult> winners, List<CvResult> all) {
            this.bestFactories = bestFactories;
            this.winners = winners;
            this.all = all;
        }
    }
}
