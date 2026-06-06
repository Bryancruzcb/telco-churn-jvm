package com.example.churn.data;

import org.tribuo.MutableDataset;
import org.tribuo.classification.Label;

/** Immutable holder for a train/test dataset pair. */
public final class TrainTestData {

    private final MutableDataset<Label> train;
    private final MutableDataset<Label> test;

    public TrainTestData(MutableDataset<Label> train, MutableDataset<Label> test) {
        this.train = train;
        this.test = test;
    }

    public MutableDataset<Label> train() {
        return train;
    }

    public MutableDataset<Label> test() {
        return test;
    }
}
