package com.example.churn.bank;

import com.example.churn.model.AucCalculator;
import org.tribuo.Dataset;
import org.tribuo.Example;
import org.tribuo.Model;
import org.tribuo.MutableDataset;
import org.tribuo.Trainer;
import org.tribuo.classification.Label;
import org.tribuo.classification.LabelFactory;
import org.tribuo.classification.dtree.CARTClassificationTrainer;
import org.tribuo.classification.dtree.impurity.GiniIndex;
import org.tribuo.classification.ensemble.AdaBoostTrainer;
import org.tribuo.classification.ensemble.VotingCombiner;
import org.tribuo.classification.sgd.linear.LinearSGDTrainer;
import org.tribuo.classification.sgd.objectives.LogMulticlass;
import org.tribuo.common.tree.RandomForestTrainer;
import org.tribuo.data.columnar.FieldProcessor;
import org.tribuo.data.columnar.ResponseProcessor;
import org.tribuo.data.columnar.RowProcessor;
import org.tribuo.data.columnar.processors.field.DoubleFieldProcessor;
import org.tribuo.data.columnar.processors.field.IdentityProcessor;
import org.tribuo.data.columnar.processors.response.FieldResponseProcessor;
import org.tribuo.data.csv.CSVDataSource;
import org.tribuo.evaluation.TrainTestSplitter;
import org.tribuo.math.optimisers.AdaGrad;
import org.tribuo.transform.TransformTrainer;
import org.tribuo.transform.Transformation;
import org.tribuo.transform.TransformationMap;
import org.tribuo.transform.transformations.MeanStdDevTransformation;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Generalization check: runs the SAME modelling approach the Telco app uses
 * (logistic regression, random forest, AdaBoost; champion picked by ROC-AUC) on
 * a SECOND, structurally different churn dataset — the Bank Customer Churn set —
 * to show the pipeline isn't Telco-specific. Self-contained, so it doesn't touch
 * the Telco app at all.
 *
 * <p>Run (from telco-churn/java, after {@code scripts/fetch_bank_data.sh}):
 * <pre>
 *   mvn -q clean package
 *   java -cp target/telco-churn-java.jar com.example.churn.bank.BankChurnDemo
 * </pre>
 */
public final class BankChurnDemo {

    private static final String TARGET = "Exited";           // 1 = churned, 0 = stayed
    private static final String POSITIVE = "1";
    private static final List<String> NUMERIC = List.of(
            "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary");
    private static final List<String> CATEGORICAL = List.of("Geography", "Gender");
    private static final long SEED = Trainer.DEFAULT_SEED;

    public static void main(String[] args) {
        java.util.logging.Logger.getLogger("org.tribuo")
                .setLevel(java.util.logging.Level.WARNING);

        Path csv = Paths.get(args.length > 0 ? args[0] : "data/Churn_Modelling.csv");

        LabelFactory labelFactory = new LabelFactory();
        Map<String, FieldProcessor> fields = new LinkedHashMap<>();
        for (String f : NUMERIC) {
            fields.put(f, new DoubleFieldProcessor(f));
        }
        for (String f : CATEGORICAL) {
            fields.put(f, new IdentityProcessor(f));
        }
        ResponseProcessor<Label> response =
                new FieldResponseProcessor<>(TARGET, "0", labelFactory);
        RowProcessor<Label> rowProcessor = new RowProcessor<>(response, fields);

        CSVDataSource<Label> source = new CSVDataSource<>(csv, rowProcessor, true);
        TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(source, 0.8, SEED);
        MutableDataset<Label> train = new MutableDataset<>(splitter.getTrain());
        MutableDataset<Label> test = new MutableDataset<>(splitter.getTest());

        System.out.printf("Bank Customer Churn — trained on %d, tested on %d (%.1f%% churn)%n",
                train.size(), test.size(), 100.0 * positiveFraction(test));

        Map<String, Trainer<Label>> models = new LinkedHashMap<>();
        models.put("logistic_regression", scaledLogistic());
        models.put("random_forest",
                new RandomForestTrainer<>(cart(Integer.MAX_VALUE, 5.0f, 0.5f), new VotingCombiner(), 300));
        models.put("adaboost",
                new AdaBoostTrainer(cart(4, 1e-5f, 1.0f), 200));

        System.out.println("\nmodel                 ROC-AUC");
        String best = null;
        double bestAuc = Double.NEGATIVE_INFINITY;
        for (Map.Entry<String, Trainer<Label>> e : models.entrySet()) {
            try {
                Model<Label> model = e.getValue().train(train);
                double auc = positiveClassAuc(model, test);
                System.out.printf("  %-20s %.3f%n", e.getKey(), auc);
                if (!Double.isNaN(auc) && auc > bestAuc) {
                    bestAuc = auc;
                    best = e.getKey();
                }
            } catch (Exception | LinkageError ex) {
                System.out.printf("  %-20s skipped — %s%n", e.getKey(), ex.getMessage());
            }
        }
        if (best != null) {
            System.out.printf("%nChampion: %s (ROC-AUC %.3f). Same pipeline, a different dataset.%n",
                    best, bestAuc);
        }
    }

    private static CARTClassificationTrainer cart(int maxDepth, float minChildWeight, float fractionFeatures) {
        return new CARTClassificationTrainer(
                maxDepth, minChildWeight, 0.0f, fractionFeatures, false, new GiniIndex(), SEED);
    }

    /**
     * Logistic regression with the numeric columns standardised. SGD needs scaled
     * features, and the bank columns (Balance, EstimatedSalary, CreditScore, …) span
     * hugely different ranges — unscaled, the model collapses to ~0.5 AUC. Trees don't
     * care about scale, which is why the forest and AdaBoost were fine without this.
     */
    private static org.tribuo.Trainer<Label> scaledLogistic() {
        Map<String, List<Transformation>> perField = new HashMap<>();
        for (String f : NUMERIC) {
            perField.put(f, List.of(new MeanStdDevTransformation()));
        }
        TransformationMap scaling = new TransformationMap(new ArrayList<Transformation>(), perField);
        return new TransformTrainer<>(
                new LinearSGDTrainer(new LogMulticlass(), new AdaGrad(1.0, 0.1), 50, SEED), scaling);
    }

    /** ROC-AUC for the churned ("1") class, via the project's shared AUC calculator. */
    private static double positiveClassAuc(Model<Label> model, Dataset<Label> test) {
        List<double[]> scoreLabels = new ArrayList<>();
        for (Example<Label> ex : test) {
            double score = 0.0;
            for (Map.Entry<String, Label> e : model.predict(ex).getOutputScores().entrySet()) {
                if (POSITIVE.equals(e.getKey().trim())) {
                    score = e.getValue().getScore();
                }
            }
            double y = POSITIVE.equals(ex.getOutput().getLabel().trim()) ? 1.0 : 0.0;
            scoreLabels.add(new double[]{score, y});
        }
        return AucCalculator.rocAuc(scoreLabels);
    }

    private static double positiveFraction(Dataset<Label> data) {
        long pos = 0;
        long n = 0;
        for (Example<Label> ex : data) {
            if (POSITIVE.equals(ex.getOutput().getLabel().trim())) {
                pos++;
            }
            n++;
        }
        return n == 0 ? 0.0 : (double) pos / n;
    }

    private BankChurnDemo() {
    }
}
