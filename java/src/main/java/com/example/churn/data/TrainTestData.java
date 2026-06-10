package com.example.churn.data;

import org.tribuo.Dataset;
import org.tribuo.classification.Label;

/** Immutable holder for a train/test dataset pair. */
public final class TrainTestData {

    private final Dataset<Label> train;
    private final Dataset<Label> test;

    public TrainTestData(Dataset<Label> train, Dataset<Label> test) {
        this.train = train;
        this.test = test;
    }

    public Dataset<Label> train() {
        return train;
    }

    public Dataset<Label> test() {
        return test;
    }
}
