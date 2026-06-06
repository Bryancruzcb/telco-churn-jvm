package com.example.churn.model;

import com.example.churn.data.Schema;
import org.tribuo.Dataset;
import org.tribuo.Example;
import org.tribuo.Model;
import org.tribuo.Prediction;
import org.tribuo.classification.Label;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * ROC-AUC from predicted P(churn) via the Mann–Whitney U statistic (average
 * ranks for ties). Pure and self-contained, so it doesn't depend on a specific
 * Tribuo evaluation method and is easy to unit-test.
 */
public final class AucCalculator {

    /** Immutable (score, isChurn) pair — clearer than a raw double[] tuple. */
    private static final class ScoredPoint {
        final double score;
        final boolean churn;

        ScoredPoint(double score, boolean churn) {
            this.score = score;
            this.churn = churn;
        }
    }

    /**
     * P(churn) from a Tribuo output-score map, matching the churn label leniently
     * (case/whitespace-insensitive) so it works whatever form Tribuo returns.
     */
    public static double churnScore(Map<String, Label> outputScores) {
        for (Map.Entry<String, Label> e : outputScores.entrySet()) {
            if (Schema.isChurn(e.getKey())) {
                return e.getValue().getScore();
            }
        }
        return 0.0;
    }

    public static double rocAuc(Model<Label> model, Dataset<Label> test) {
        List<ScoredPoint> points = new ArrayList<>();
        for (Example<Label> ex : test) {
            Prediction<Label> p = model.predict(ex);
            double s = churnScore(p.getOutputScores());
            boolean churn = Schema.isChurn(ex.getOutput().getLabel());
            points.add(new ScoredPoint(s, churn));
        }

        long positives = points.stream().filter(pt -> pt.churn).count();
        long negatives = points.size() - positives;
        if (positives == 0 || negatives == 0) {
            return Double.NaN;
        }

        points.sort((a, b) -> Double.compare(a.score, b.score));
        double[] ranks = new double[points.size()];
        int i = 0;
        while (i < points.size()) {
            int j = i;
            while (j < points.size() - 1 && points.get(j + 1).score == points.get(i).score) {
                j++;
            }
            double avgRank = (i + j) / 2.0 + 1.0; // 1-based ranks
            for (int k = i; k <= j; k++) {
                ranks[k] = avgRank;
            }
            i = j + 1;
        }

        double sumRankPos = 0.0;
        for (int k = 0; k < points.size(); k++) {
            if (points.get(k).churn) {
                sumRankPos += ranks[k];
            }
        }
        return (sumRankPos - positives * (positives + 1) / 2.0)
                / ((double) positives * negatives);
    }

    private AucCalculator() {
    }
}
