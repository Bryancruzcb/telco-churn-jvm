package com.example.churn.model;

import java.util.List;

/**
 * Platt scaling: maps a raw model score to a calibrated probability via
 * {@code sigmoid(a*score + b)}, where {@code a} and {@code b} are fit by logistic
 * regression (gradient descent) on held-out (score, label) pairs. This makes the
 * displayed "churn probability" trustworthy — e.g. customers shown ~0.7 should
 * actually churn ~70% of the time.
 *
 * <p>Platt scaling is monotonic, so it does NOT change ROC-AUC, PR-AUC, or the
 * ranking of customers — only the probability values (and therefore the risk-tier
 * cut-offs that act on them).
 */
public final class PlattCalibrator {

    public final double a;
    public final double b;

    public PlattCalibrator(double a, double b) {
        this.a = a;
        this.b = b;
    }

    /** Calibrated probability for a raw score. */
    public double calibrate(double rawScore) {
        return 1.0 / (1.0 + Math.exp(-(a * rawScore + b)));
    }

    /**
     * Fit {@code a}, {@code b} by minimising log-loss over the (score, label) pairs
     * (each {@code double[]} is {@code [score, label]}, label 0 or 1). Pure Java —
     * no external dependency. Returns the identity-ish {@code a=1, b=0} if there's no
     * data or the fit diverges.
     */
    public static PlattCalibrator fit(List<double[]> scoreLabels) {
        int n = scoreLabels.size();
        if (n == 0) {
            return new PlattCalibrator(1.0, 0.0);
        }
        double a = 1.0;
        double b = 0.0;
        double lr = 1.0;
        for (int iter = 0; iter < 3000; iter++) {
            double gradA = 0.0;
            double gradB = 0.0;
            for (double[] pair : scoreLabels) {
                double score = pair[0];
                double label = pair[1];
                double q = 1.0 / (1.0 + Math.exp(-(a * score + b)));
                gradA += (q - label) * score;
                gradB += (q - label);
            }
            a -= lr * gradA / n;
            b -= lr * gradB / n;
        }
        if (!Double.isFinite(a) || !Double.isFinite(b)) {
            return new PlattCalibrator(1.0, 0.0);
        }
        return new PlattCalibrator(a, b);
    }
}
