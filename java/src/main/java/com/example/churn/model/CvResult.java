package com.example.churn.model;

/**
 * Cross-validation summary for one model: mean / standard-deviation ROC-AUC and
 * mean recall across the folds. Immutable value type.
 */
public final class CvResult {

    public final String name;
    public final double aucMean;
    public final double aucStd;
    public final double recallMean;
    public final int folds;

    public CvResult(String name, double aucMean, double aucStd, double recallMean, int folds) {
        this.name = name;
        this.aucMean = aucMean;
        this.aucStd = aucStd;
        this.recallMean = recallMean;
        this.folds = folds;
    }
}
