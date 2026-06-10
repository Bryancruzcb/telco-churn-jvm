package com.example.churn.model;

import com.example.churn.data.Schema;
import com.oracle.labs.mlrg.olcut.util.Pair;
import org.tribuo.Dataset;
import org.tribuo.Example;
import org.tribuo.Feature;
import org.tribuo.Model;
import org.tribuo.classification.Label;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Held-out analyses that round out the model story:
 * <ul>
 *   <li>{@link #fairness} — per-subgroup performance: does the model rank/flag churn
 *       equally well across demographic groups?</li>
 *   <li>{@link #featureImportance} — the champion's built-in feature importances,
 *       aggregated from one-hot names ("Contract@Two year") back to original columns.</li>
 * </ul>
 * Both run on the held-out test set, so the numbers are honest (no training rows).
 */
public final class Analysis {

    /** Demographic columns to audit. All categorical, so each is a "field@value" feature. */
    private static final List<String> SUBGROUP_FIELDS =
            List.of("gender", "SeniorCitizen", "Partner", "Dependents");

    /** Per-subgroup metrics on the held-out test set: n, churn rate, recall@0.5, ROC-AUC. */
    public static List<Map<String, Object>> fairness(Model<Label> model, Dataset<Label> test) {
        Map<String, Map<String, List<double[]>>> grouped = new LinkedHashMap<>();
        for (String f : SUBGROUP_FIELDS) {
            grouped.put(f, new TreeMap<>());
        }
        for (Example<Label> ex : test) {
            double score = AucCalculator.churnScore(model.predict(ex).getOutputScores());
            double y = Schema.isChurn(ex.getOutput().getLabel()) ? 1.0 : 0.0;
            for (Feature feat : ex) {
                String name = feat.getName();
                int at = name.indexOf('@');
                if (at <= 0) {
                    continue;
                }
                String field = name.substring(0, at);
                if (grouped.containsKey(field)) {
                    grouped.get(field)
                            .computeIfAbsent(name.substring(at + 1), k -> new ArrayList<>())
                            .add(new double[]{score, y});
                }
            }
        }

        List<Map<String, Object>> out = new ArrayList<>();
        for (String field : SUBGROUP_FIELDS) {
            for (Map.Entry<String, List<double[]>> e : grouped.get(field).entrySet()) {
                List<double[]> pairs = e.getValue();
                long n = pairs.size();
                long pos = pairs.stream().filter(p -> p[1] == 1.0).count();
                long tp = pairs.stream().filter(p -> p[1] == 1.0 && p[0] >= 0.5).count();
                double recall = pos == 0 ? Double.NaN : (double) tp / pos;
                double auc = AucCalculator.rocAuc(pairs);
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("attr", field);
                m.put("value", e.getKey());
                m.put("n", n);
                m.put("churn_rate", round(pos / (double) n));
                m.put("recall", Double.isNaN(recall) ? null : round(recall));
                m.put("roc_auc", Double.isNaN(auc) ? null : round(auc));
                out.add(m);
            }
        }
        return out;
    }

    /** Champion's top features, aggregated from one-hot names back to original columns. */
    public static List<Map<String, Object>> featureImportance(Model<Label> model, int topN) {
        Map<String, List<Pair<String, Double>>> top;
        try {
            top = model.getTopFeatures(-1);
        } catch (RuntimeException ex) {
            return List.of();
        }
        if (top == null || top.isEmpty()) {
            return List.of();
        }
        List<Pair<String, Double>> feats = null;
        for (Map.Entry<String, List<Pair<String, Double>>> e : top.entrySet()) {
            if (Schema.isChurn(e.getKey())) {
                feats = e.getValue();
                break;
            }
        }
        if (feats == null) {
            feats = top.getOrDefault(Model.ALL_OUTPUTS, top.values().iterator().next());
        }

        Map<String, Double> agg = new LinkedHashMap<>();
        for (Pair<String, Double> p : feats) {
            String fn = p.getA();
            if (fn == null || Model.BIAS_FEATURE.equals(fn)) {
                continue;
            }
            int at = fn.indexOf('@');
            String field = at > 0 ? fn.substring(0, at) : fn;
            agg.merge(field, Math.abs(p.getB()), Double::sum);
        }

        List<Map<String, Object>> out = new ArrayList<>();
        agg.entrySet().stream()
                .sorted((a, b) -> Double.compare(b.getValue(), a.getValue()))
                .limit(topN)
                .forEach(e -> {
                    Map<String, Object> m = new LinkedHashMap<>();
                    m.put("feature", e.getKey());
                    m.put("weight", round(e.getValue()));
                    out.add(m);
                });
        return out;
    }

    private static double round(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }

    private Analysis() {
    }
}
