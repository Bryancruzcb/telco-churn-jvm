package com.example.churn.data;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;

/**
 * Generates a synthetic, Telco-shaped CSV so the project runs with zero external
 * dependencies (no Python needed). The relationships are deliberately simple —
 * for real results, download the actual Kaggle dataset (see README).
 */
public final class SampleData {

    private static final String[] HEADER = {
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges", "Churn"
    };

    /** Generate the default dataset (1,500 rows, fixed seed for reproducibility). */
    public static void generate(Path out) throws IOException {
        generate(out, 1500, 42L);
    }

    public static void generate(Path out, int n, long seed) throws IOException {
        Random rng = new Random(seed);
        String[] yesNo = {"Yes", "No"};
        String[] lines = {"Yes", "No", "No phone service"};
        String[] internet = {"DSL", "Fiber optic", "No"};
        String[] service = {"Yes", "No", "No internet service"};
        String[] contracts = {"Month-to-month", "One year", "Two year"};
        String[] payments = {"Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"};

        StringBuilder sb = new StringBuilder();
        sb.append(String.join(",", HEADER)).append('\n');

        for (int i = 0; i < n; i++) {
            int tenure = rng.nextInt(73);                       // 0..72
            double monthly = round2(18 + rng.nextDouble() * (120 - 18));
            double total = round2(tenure * monthly);
            String contract = pick(rng, contracts);
            String payment = pick(rng, payments);

            // Churn likelihood rises for month-to-month, short tenure, high charges,
            // and electronic-check payment — so the models have real signal to learn.
            double z = -1.0
                + (contract.equals("Month-to-month") ? 1.4 : 0.0)
                + (tenure < 12 ? 1.2 : 0.0)
                + (payment.equals("Electronic check") ? 0.9 : 0.0)
                + 0.015 * (monthly - 65);
            double prob = 1.0 / (1.0 + Math.exp(-z));
            String churn = rng.nextDouble() < prob ? "Yes" : "No";

            String[] row = {
                String.format(Locale.US, "%04d-ABCD", i),
                pick(rng, new String[]{"Male", "Female"}),
                String.valueOf(rng.nextInt(2)),
                pick(rng, yesNo),
                pick(rng, yesNo),
                String.valueOf(tenure),
                pick(rng, yesNo),
                pick(rng, lines),
                pick(rng, internet),
                pick(rng, service),
                pick(rng, service),
                pick(rng, service),
                pick(rng, service),
                pick(rng, service),
                pick(rng, service),
                contract,
                pick(rng, yesNo),
                payment,
                String.format(Locale.US, "%.2f", monthly),
                String.format(Locale.US, "%.2f", total),
                churn
            };
            sb.append(String.join(",", row)).append('\n');
        }

        Path parent = out.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Files.writeString(out, sb.toString());
    }

    private static String pick(Random rng, String[] options) {
        return options[rng.nextInt(options.length)];
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private SampleData() {
    }
}
