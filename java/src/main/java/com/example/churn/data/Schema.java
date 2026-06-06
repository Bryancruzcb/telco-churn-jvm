package com.example.churn.data;

import java.util.List;

/** Dataset schema constants for the IBM Telco Customer Churn data. */
public final class Schema {

    public static final String TARGET = "Churn";
    public static final String CHURN_LABEL = "Yes";
    public static final String STAY_LABEL = "No";

    /** Engineered numeric features computed by {@link Features} (not in the raw CSV). */
    public static final List<String> DERIVED_FIELDS =
            List.of("numAddons", "avgMonthlySpend", "chargeDelta");

    public static final List<String> NUMERIC_FIELDS =
            List.of("tenure", "MonthlyCharges", "TotalCharges",
                    "numAddons", "avgMonthlySpend", "chargeDelta");

    public static final List<String> CATEGORICAL_FIELDS = List.of(
            "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod");

    /**
     * True if a label means "churn". Tribuo can hand labels back with different
     * casing/whitespace than the raw CSV, so we compare leniently.
     */
    public static boolean isChurn(String label) {
        return label != null && label.trim().equalsIgnoreCase(CHURN_LABEL);
    }

    /** True if a label means "stay" (lenient on case/whitespace). */
    public static boolean isStay(String label) {
        return label != null && label.trim().equalsIgnoreCase(STAY_LABEL);
    }

    private Schema() {
    }
}
