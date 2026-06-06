package com.example.churn.scoring;

/** Risk band that owns its probability thresholds (single source of truth). */
public enum RiskTier {
    HIGH(0.66),
    MEDIUM(0.33),
    LOW(0.0);

    private final double minProbability;

    RiskTier(double minProbability) {
        this.minProbability = minProbability;
    }

    public static RiskTier classify(double probability) {
        if (probability >= HIGH.minProbability) {
            return HIGH;
        } else if (probability >= MEDIUM.minProbability) {
            return MEDIUM;
        }
        return LOW;
    }
}
