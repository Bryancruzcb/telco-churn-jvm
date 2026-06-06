package com.example.churn.data;

import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

class FeaturesTest {

    @Test
    void derivesAddonsSpendAndDelta() {
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("OnlineSecurity", "Yes");
        c.put("TechSupport", "Yes");
        c.put("OnlineBackup", "No");
        c.put("tenure", 12);
        c.put("TotalCharges", 600);
        c.put("MonthlyCharges", 55);

        Map<String, String> d = Features.derive(c);
        assertEquals("2", d.get("numAddons"));
        assertEquals("50.00", d.get("avgMonthlySpend")); // 600 / 12
        assertEquals("5.00", d.get("chargeDelta"));       // 55 - 50
    }

    @Test
    void handlesTenureZeroAndBlankCharges() {
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("tenure", "0");
        c.put("TotalCharges", " ");   // blank, as 11 rows are in the real data
        c.put("MonthlyCharges", "20");

        Map<String, String> d = Features.derive(c);
        assertEquals("0", d.get("numAddons"));
        assertEquals("0.00", d.get("avgMonthlySpend")); // 0 / max(0, 1)
        assertEquals("20.00", d.get("chargeDelta"));    // 20 - 0
    }
}
