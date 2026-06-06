package com.example.churn.model;

import org.tribuo.Model;
import org.tribuo.classification.Label;

import java.util.List;
import java.util.Map;

/** Immutable bundle of all trained models, their metrics, and the chosen best. */
public final class TrainingOutcome {

    public final Map<String, Model<Label>> models;
    public final List<ModelResult> results;
    public final String bestName;

    public TrainingOutcome(Map<String, Model<Label>> models,
                           List<ModelResult> results, String bestName) {
        this.models = models;
        this.results = results;
        this.bestName = bestName;
    }

    public Model<Label> bestModel() {
        return models.get(bestName);
    }
}
