package com.example.churn.model;

import org.tribuo.Model;
import org.tribuo.classification.Label;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;

/** Saves and loads a trained Tribuo model via Java serialization. */
public final class ModelStore {

    public static void save(Model<Label> model, Path path) throws IOException {
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        try (ObjectOutputStream oos = new ObjectOutputStream(
                new BufferedOutputStream(Files.newOutputStream(path)))) {
            oos.writeObject(model);
        }
    }

    @SuppressWarnings("unchecked")
    public static Model<Label> load(Path path) throws IOException, ClassNotFoundException {
        try (ObjectInputStream ois = new ObjectInputStream(
                new BufferedInputStream(Files.newInputStream(path)))) {
            return (Model<Label>) ois.readObject();
        }
    }

    private ModelStore() {
    }
}
