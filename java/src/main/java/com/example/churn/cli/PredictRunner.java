package com.example.churn.cli;

import com.example.churn.App;
import com.example.churn.scoring.ChurnScorer;
import com.example.churn.scoring.RiskTier;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;

/** Orchestrates the `predict` command: load model, score one customer. */
public final class PredictRunner {

    public static void run(String[] args) throws Exception {
        Path modelPath = Paths.get(App.arg(args, "--model", "models/churn_model.ser"));
        String json = App.arg(args, "--json", null);

        ObjectMapper mapper = new ObjectMapper();
        Map<String, Object> input = (json == null)
                ? ChurnScorer.defaultCustomer()
                : mapper.readValue(json, new TypeReference<Map<String, Object>>() {});

        Map<String, Object> customer = ChurnScorer.defaultCustomer();
        customer.putAll(input);

        ChurnScorer scorer = ChurnScorer.fromFile(modelPath);
        double probability = scorer.score(customer);

        System.out.printf("Churn probability: %.1f%%%n", probability * 100.0);
        System.out.println("Risk tier: " + RiskTier.classify(probability));
    }

    private PredictRunner() {
    }
}
