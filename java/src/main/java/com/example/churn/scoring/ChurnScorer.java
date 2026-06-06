package com.example.churn.scoring;

import com.example.churn.data.DataLoader;
import com.example.churn.data.Schema;
import com.example.churn.data.TrainTestData;
import com.example.churn.model.AucCalculator;
import com.example.churn.model.ModelStore;
import com.example.churn.model.PlattCalibrator;
import org.tribuo.Example;
import org.tribuo.Model;
import org.tribuo.Prediction;
import org.tribuo.classification.Label;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Scores a single customer with a trained model. Shared by the CLI and the REST
 * API so they behave identically.
 */
public final class ChurnScorer {

    private final Model<Label> model;
    private final DataLoader loader;
    private final PlattCalibrator calibrator;

    public ChurnScorer(Model<Label> model) {
        this(model, null);
    }

    public ChurnScorer(Model<Label> model, PlattCalibrator calibrator) {
        this.model = model;
        this.loader = new DataLoader();
        this.calibrator = calibrator;
    }

    /** Apply Platt calibration if available, else return the raw score unchanged. */
    private double applyCalibration(double rawScore) {
        return calibrator == null ? rawScore : calibrator.calibrate(rawScore);
    }

    public static ChurnScorer fromFile(Path modelPath)
            throws IOException, ClassNotFoundException {
        Model<Label> model = ModelStore.load(modelPath);
        return new ChurnScorer(model, loadCalibration(modelPath.resolveSibling("calibration.txt")));
    }

    /** Load Platt parameters from a sibling "calibration.txt" ("a b"); null if absent/unreadable. */
    private static PlattCalibrator loadCalibration(Path path) {
        try {
            if (Files.exists(path)) {
                String[] parts = Files.readString(path).trim().split("\\s+");
                if (parts.length >= 2) {
                    return new PlattCalibrator(Double.parseDouble(parts[0]), Double.parseDouble(parts[1]));
                }
            }
        } catch (Exception ignored) {
            // fall back to uncalibrated scoring
        }
        return null;
    }

    /** @return probability (0..1) that this customer churns. */
    public double score(Map<String, Object> customer) throws IOException {
        Example<Label> example = loader.exampleFromCustomer(customer);
        Prediction<Label> prediction = model.predict(example);
        return applyCalibration(AucCalculator.churnScore(prediction.getOutputScores()));
    }

    /**
     * Score many customers at once. Each input map should already be complete
     * (merge onto {@link #defaultCustomer()} first). Returns one probability per
     * input row, in order; a row that cannot be scored comes back as {@code NaN}.
     */
    public List<Double> scoreAll(List<Map<String, Object>> customers) throws IOException {
        List<Example<Label>> examples = loader.examplesFromCustomers(customers);
        if (examples.size() == customers.size()) {
            List<Double> out = new ArrayList<>(examples.size());
            for (Example<Label> ex : examples) {
                out.add(applyCalibration(AucCalculator.churnScore(model.predict(ex).getOutputScores())));
            }
            return out;
        }
        // A row was dropped during the bulk encode (e.g. an unparseable value), so
        // the fast path is misaligned — score each row on its own to stay 1:1.
        List<Double> out = new ArrayList<>(customers.size());
        for (Map<String, Object> customer : customers) {
            try {
                out.add(score(customer));
            } catch (Exception e) {
                out.add(Double.NaN);
            }
        }
        return out;
    }

    /**
     * Re-create the held-out test set (same split as training) and score it with
     * the loaded model. Returns one {@code [probability, actualChurn]} pair per
     * test row, where {@code actualChurn} is 1.0 for a true churner else 0.0.
     * Used by the UI to draw the threshold/confusion/ROC/PR views.
     */
    public List<double[]> testSetScores(Path csvPath, double trainFraction, long seed) {
        TrainTestData data = loader.trainTestSplit(csvPath, trainFraction, seed);
        List<double[]> out = new ArrayList<>(data.test().size());
        for (Example<Label> ex : data.test()) {
            double p = applyCalibration(AucCalculator.churnScore(model.predict(ex).getOutputScores()));
            double y = Schema.isChurn(ex.getOutput().getLabel()) ? 1.0 : 0.0;
            out.add(new double[]{p, y});
        }
        return out;
    }

    /** A representative customer; defaults keep the schema complete for partial input. */
    public static Map<String, Object> defaultCustomer() {
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("gender", "Female");
        c.put("SeniorCitizen", 0);
        c.put("Partner", "Yes");
        c.put("Dependents", "No");
        c.put("tenure", 3);
        c.put("PhoneService", "Yes");
        c.put("MultipleLines", "No");
        c.put("InternetService", "Fiber optic");
        c.put("OnlineSecurity", "No");
        c.put("OnlineBackup", "No");
        c.put("DeviceProtection", "No");
        c.put("TechSupport", "No");
        c.put("StreamingTV", "No");
        c.put("StreamingMovies", "No");
        c.put("Contract", "Month-to-month");
        c.put("PaperlessBilling", "Yes");
        c.put("PaymentMethod", "Electronic check");
        c.put("MonthlyCharges", 95.0);
        c.put("TotalCharges", 285.0);
        return c;
    }
}
