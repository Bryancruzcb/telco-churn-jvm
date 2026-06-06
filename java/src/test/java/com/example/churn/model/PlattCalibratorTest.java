package com.example.churn.model;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PlattCalibratorTest {

    @Test
    void calibrateStaysInUnitIntervalAndIsMonotonic() {
        // Scores that cleanly separate the two classes (low score -> stay, high -> churn).
        List<double[]> data = new ArrayList<>();
        for (int i = 0; i < 50; i++) {
            data.add(new double[]{0.2, 0.0});
            data.add(new double[]{0.8, 1.0});
        }
        PlattCalibrator c = PlattCalibrator.fit(data);

        double lo = c.calibrate(0.1);
        double hi = c.calibrate(0.9);
        assertTrue(lo >= 0.0 && lo <= 1.0, "calibrated probability must be in [0,1]");
        assertTrue(hi >= 0.0 && hi <= 1.0, "calibrated probability must be in [0,1]");
        assertTrue(hi > lo, "a higher raw score must map to a higher calibrated probability");
    }

    @Test
    void emptyDataGivesIdentityParameters() {
        PlattCalibrator c = PlattCalibrator.fit(new ArrayList<>());
        assertEquals(1.0, c.a, 1e-9);
        assertEquals(0.0, c.b, 1e-9);
    }
}
