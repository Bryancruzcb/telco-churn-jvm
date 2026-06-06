package com.example.churn.data;

import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Derived features computed from the base Telco columns. The SAME method is used
 * to augment the training CSV and to encode a customer for scoring, so the two can
 * never drift apart (no separate formula in the data-prep script).
 *
 * <ul>
 *   <li>{@code numAddons} — how many of the six add-on services are subscribed;
 *       more services generally means lower churn.</li>
 *   <li>{@code avgMonthlySpend} — {@code TotalCharges / max(tenure, 1)}, the
 *       customer's average monthly spend over their lifetime.</li>
 *   <li>{@code chargeDelta} — {@code MonthlyCharges - avgMonthlySpend}; positive
 *       means the customer currently pays more than their historical average (a
 *       recent price rise / upsell), which tends to raise churn risk.</li>
 * </ul>
 */
public final class Features {

    private static final String[] ADDONS = {
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    };

    /** Compute the {@link Schema#DERIVED_FIELDS} from a row's base values (robust to blanks). */
    public static Map<String, String> derive(Map<String, Object> base) {
        int numAddons = 0;
        for (String addon : ADDONS) {
            if ("Yes".equalsIgnoreCase(str(base.get(addon)))) {
                numAddons++;
            }
        }
        double total = num(base.get("TotalCharges"));
        double tenure = num(base.get("tenure"));
        double monthly = num(base.get("MonthlyCharges"));
        double avgMonthlySpend = total / Math.max(tenure, 1.0);
        double chargeDelta = monthly - avgMonthlySpend;

        Map<String, String> derived = new LinkedHashMap<>();
        derived.put("numAddons", String.valueOf(numAddons));
        derived.put("avgMonthlySpend", String.format(Locale.US, "%.2f", avgMonthlySpend));
        derived.put("chargeDelta", String.format(Locale.US, "%.2f", chargeDelta));
        return derived;
    }

    private static String str(Object o) {
        return o == null ? "" : String.valueOf(o).trim();
    }

    private static double num(Object o) {
        String s = str(o);
        if (s.isEmpty()) {
            return 0.0;
        }
        try {
            return Double.parseDouble(s);
        } catch (NumberFormatException e) {
            return 0.0;
        }
    }

    private Features() {
    }
}
