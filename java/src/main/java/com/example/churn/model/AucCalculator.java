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

    /**
     * Area under the precision–recall curve (average precision) for the churn
     * ("Yes") class. More informative than ROC-AUC under class imbalance.
     */
    public static double prAuc(Model<Label> model, Dataset<Label> test) {
        List<ScoredPoint> points = new ArrayList<>();
        for (Example<Label> ex : test) {
            double s = churnScore(model.predict(ex).getOutputScores());
            points.add(new ScoredPoint(s, Schema.isChurn(ex.getOutput().getLabel())));
        }
        long totalPositives = points.stream().filter(p -> p.churn).count();
        if (totalPositives == 0) {
            return Double.NaN;
        }
        points.sort((a, b) -> Double.compare(b.score, a.score)); // highest score first

        double ap = 0.0;
        long tp = 0;
        long fp = 0;
        double prevRecall = 0.0;
        int i = 0;
        while (i < points.size()) {
            double s = points.get(i).score;
            while (i < points.size() && points.get(i).score == s) { // ties together
                if (points.get(i).churn) {
                    tp++;
                } else {
                    fp++;
                }
                i++;
            }
            double recall = (double) tp / totalPositives;
            double precision = (double) tp / (tp + fp);
            ap += (recall - prevRecall) * precision;
            prevRecall = recall;
        }
        return ap;
    }

    /** ROC-AUC from pre-computed (score, label) pairs, where label 1.0 = churn. */
    public static double rocAuc(List<double[]> scoreLabels) {
        long pos = 0;
        for (double[] s : scoreLabels) {
            if (s[1] == 1.0) {
                pos++;
            }
        }
        long neg = scoreLabels.size() - pos;
        if (pos == 0 || neg == 0) {
            return Double.NaN;
        }
        List<double[]> pts = new ArrayList<>(scoreLabels);
        pts.sort((a, b) -> Double.compare(a[0], b[0]));
        double[] ranks = new double[pts.size()];
        int i = 0;
        while (i < pts.size()) {
            int j = i;
            while (j < pts.size() - 1 && pts.get(j + 1)[0] == pts.get(i)[0]) {
                j++;
            }
            double avg = (i + j) / 2.0 + 1.0;
            for (int k = i; k <= j; k++) {
                ranks[k] = avg;
            }
            i = j + 1;
        }
        double sumPos = 0.0;
        for (int k = 0; k < pts.size(); k++) {
            if (pts.get(k)[1] == 1.0) {
                sumPos += ranks[k];
            }
        }
        return (sumPos - pos * (pos + 1) / 2.0) / ((double) pos * neg);
    }

    private AucCalculator() {
    }
}
