package com.example.churn.scoring;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class RiskTierTest {

    @Test
    void classifiesByThreshold() {
        assertEquals(RiskTier.HIGH, RiskTier.classify(1.0));
        assertEquals(RiskTier.HIGH, RiskTier.classify(0.70));
        assertEquals(RiskTier.HIGH, RiskTier.classify(0.66));   // lower boundary of HIGH
        assertEquals(RiskTier.MEDIUM, RiskTier.classify(0.50));
        assertEquals(RiskTier.MEDIUM, RiskTier.classify(0.33)); // lower boundary of MEDIUM
        assertEquals(RiskTier.LOW, RiskTier.classify(0.32));
        assertEquals(RiskTier.LOW, RiskTier.classify(0.0));
    }
}
