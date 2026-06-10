package com.example.churn.model;

/** Immutable metrics for one model on the churn ("Yes") class. */
public final class ModelResult {

    public final String name;
    public final double precision;
    public final double recall;
    public final double f1;
    public final double rocAuc;
    public final double prAuc;

    public ModelResult(String name, double precision, double recall, double f1,
                       double rocAuc, double prAuc) {
        this.name = name;
        this.precision = precision;
        this.recall = recall;
        this.f1 = f1;
        this.rocAuc = rocAuc;
        this.prAuc = prAuc;
    }

    @Override
    public String toString() {
        return String.format("%-20s P=%.3f R=%.3f F1=%.3f AUC=%.3f PR-AUC=%.3f",
                name, precision, recall, f1, rocAuc, prAuc);
    }
}
