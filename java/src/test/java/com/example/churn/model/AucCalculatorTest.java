package com.example.churn.model;

import org.junit.jupiter.api.Test;
import org.tribuo.classification.Label;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

class AucCalculatorTest {

    @Test
    void churnScoreReadsTheYesProbability() {
        Map<String, Label> scores = new LinkedHashMap<>();
        scores.put("No", new Label("No", 0.3));
        scores.put("Yes", new Label("Yes", 0.7));
        assertEquals(0.7, AucCalculator.churnScore(scores), 1e-9);
    }

    @Test
    void churnScoreIsZeroWhenNoChurnClassPresent() {
        Map<String, Label> scores = new LinkedHashMap<>();
        scores.put("No", new Label("No", 1.0));
        assertEquals(0.0, AucCalculator.churnScore(scores), 1e-9);
    }
}
