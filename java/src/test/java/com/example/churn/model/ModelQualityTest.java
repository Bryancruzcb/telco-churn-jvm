package com.example.churn.model;

import com.example.churn.data.DataLoader;
import com.example.churn.data.TrainTestData;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.logging.Level;
import java.util.logging.Logger;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Guards against silent model rot — most importantly the AdaBoost collapse
 * (every weak learner reduced to a majority-class stump, giving a flat 0.500
 * ROC-AUC) that a too-large {@code minChildWeight} caused under AdaBoost's
 * normalised example weights. Trains the default configs on the real dataset
 * and asserts that no model is degenerate.
 *
 * <p>Skips (rather than fails) when the real dataset isn't present, so a fresh
 * checkout without data still builds. CI runs {@code scripts/fetch_data.sh}
 * first, so this test actually executes there.
 */
class ModelQualityTest {

    private static final Path CSV =
            Paths.get("data/WA_Fn-UseC_-Telco-Customer-Churn.csv");

    @Test
    void noModelIsDegenerateOnRealData() {
        assumeTrue(Files.exists(CSV), "real dataset missing — run scripts/fetch_data.sh");
        Logger.getLogger("org.tribuo").setLevel(Level.WARNING); // quiet the per-round logs

        DataLoader loader = new DataLoader();
        TrainTestData data = loader.trainTestSplit(CSV, 0.8, 42L);
        assumeTrue(data.train().size() > 3000,
                "looks like the small synthetic sample, not the real ~7k dataset — skipping");

        TrainingOutcome outcome = new ModelTrainer().trainAndEvaluate(data);

        // Every model must beat random by a clear margin. The AdaBoost bug showed
        // up right here as exactly 0.500, so this loop is the specific regression guard.
        for (ModelResult r : outcome.results) {
            assertTrue(r.rocAuc > 0.65,
                    r.name + " ROC-AUC collapsed to " + r.rocAuc + " (expected > 0.65)");
            assertTrue(r.recall > 0.0,
                    r.name + " predicts no churners at the default threshold (recall 0)");
        }

        // The champion should clear 0.80 on this dataset (it sits around 0.84).
        ModelResult best = outcome.results.stream()
                .filter(r -> r.name.equals(outcome.bestName))
                .findFirst()
                .orElseThrow();
        assertTrue(best.rocAuc > 0.80,
                "best model (" + best.name + ") AUC should clear 0.80, was " + best.rocAuc);
    }
}
