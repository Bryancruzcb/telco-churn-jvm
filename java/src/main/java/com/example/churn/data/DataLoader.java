package com.example.churn.data;

import org.tribuo.Example;
import org.tribuo.MutableDataset;
import org.tribuo.classification.Label;
import org.tribuo.classification.LabelFactory;
import org.tribuo.data.columnar.FieldProcessor;
import org.tribuo.data.columnar.ResponseProcessor;
import org.tribuo.data.columnar.RowProcessor;
import org.tribuo.data.columnar.processors.field.DoubleFieldProcessor;
import org.tribuo.data.columnar.processors.field.IdentityProcessor;
import org.tribuo.data.columnar.processors.response.FieldResponseProcessor;
import org.tribuo.data.csv.CSVDataSource;
import org.tribuo.evaluation.TrainTestSplitter;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Loads the Telco churn CSV with Tribuo and builds datasets. Single source of
 * truth for how columns become features, so training and scoring stay identical.
 */
public final class DataLoader {

    private final LabelFactory labelFactory = new LabelFactory();
    private final RowProcessor<Label> rowProcessor;

    public DataLoader() {
        Map<String, FieldProcessor> fieldProcessors = new LinkedHashMap<>();
        for (String f : Schema.NUMERIC_FIELDS) {
            fieldProcessors.put(f, new DoubleFieldProcessor(f));
        }
        for (String f : Schema.CATEGORICAL_FIELDS) {
            fieldProcessors.put(f, new IdentityProcessor(f));
        }
        ResponseProcessor<Label> responseProcessor =
                new FieldResponseProcessor<>(Schema.TARGET, Schema.STAY_LABEL, labelFactory);

        // BUILD NOTE: stable 2-arg constructor in Tribuo 4.3.x. If removed in a
        // future version, switch to new RowProcessor.Builder<Label>()...build(...).
        this.rowProcessor = new RowProcessor<>(responseProcessor, fieldProcessors);
    }

    public CSVDataSource<Label> source(Path csvPath) {
        return new CSVDataSource<>(csvPath, rowProcessor, true);
    }

    /** Reproducible train/test split. Augments the CSV with derived features first. */
    public TrainTestData trainTestSplit(Path csvPath, double trainFraction, long seed) {
        Path augmented = null;
        try {
            augmented = augment(csvPath);
            TrainTestSplitter<Label> splitter =
                    new TrainTestSplitter<>(source(augmented), trainFraction, seed);
            MutableDataset<Label> train = new MutableDataset<>(splitter.getTrain());
            MutableDataset<Label> test = new MutableDataset<>(splitter.getTest());
            return new TrainTestData(train, test);
        } catch (IOException e) {
            throw new RuntimeException("Failed to load/augment " + csvPath, e);
        } finally {
            if (augmented != null && !augmented.equals(csvPath)) {
                try {
                    Files.deleteIfExists(augmented);
                } catch (IOException ignored) {
                    // temp file; the OS will clean it up
                }
            }
        }
    }

    /**
     * Rewrite the raw CSV with the {@link Schema#DERIVED_FIELDS} appended, so training
     * and the on-the-fly scoring rows go through the same feature set (computed by the
     * one {@link Features#derive} method). The raw Telco data has no commas inside
     * fields, so a plain split is safe here.
     */
    private Path augment(Path rawCsv) throws IOException {
        List<String> lines = Files.readAllLines(rawCsv);
        if (lines.isEmpty()) {
            return rawCsv;
        }
        String[] header = lines.get(0).split(",", -1);
        StringBuilder sb = new StringBuilder();
        sb.append(lines.get(0));
        for (String d : Schema.DERIVED_FIELDS) {
            sb.append(',').append(d);
        }
        sb.append('\n');
        for (int r = 1; r < lines.size(); r++) {
            String line = lines.get(r);
            if (line.isEmpty()) {
                continue;
            }
            String[] cells = line.split(",", -1);
            Map<String, Object> base = new LinkedHashMap<>();
            for (int c = 0; c < header.length; c++) {
                base.put(header[c].trim(), c < cells.length ? cells[c] : "");
            }
            Map<String, String> derived = Features.derive(base);
            sb.append(line);
            for (String d : Schema.DERIVED_FIELDS) {
                sb.append(',').append(csvCell(derived.getOrDefault(d, "0")));
            }
            sb.append('\n');
        }
        Path tmp = Files.createTempFile("churn-aug-", ".csv");
        Files.writeString(tmp, sb.toString());
        return tmp;
    }

    /**
     * Encode one customer by writing a temporary one-row CSV through the SAME
     * pipeline used for training — guarantees identical feature names.
     */
    public Example<Label> exampleFromCustomer(Map<String, Object> customer) throws IOException {
        Map<String, Object> c = new LinkedHashMap<>(customer);
        c.putAll(Features.derive(customer)); // add numAddons / avgMonthlySpend

        List<String> columns = new ArrayList<>();
        columns.addAll(Schema.NUMERIC_FIELDS);
        columns.addAll(Schema.CATEGORICAL_FIELDS);
        columns.add(Schema.TARGET);

        StringBuilder header = new StringBuilder();
        StringBuilder row = new StringBuilder();
        for (int i = 0; i < columns.size(); i++) {
            String col = columns.get(i);
            if (i > 0) {
                header.append(',');
                row.append(',');
            }
            header.append(col);
            Object v = Schema.TARGET.equals(col)
                    ? c.getOrDefault(col, Schema.STAY_LABEL)
                    : c.get(col);
            row.append(csvCell(v));
        }

        Path tmp = Files.createTempFile("churn-score-", ".csv");
        try {
            Files.writeString(tmp, header.append('\n').append(row).append('\n').toString());
            MutableDataset<Label> ds = new MutableDataset<>(source(tmp));
            if (ds.size() != 1) {
                throw new IOException("Expected one scored row, got " + ds.size());
            }
            return ds.getExample(0);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /**
     * Encode many customers in one pass through the SAME pipeline used for
     * training. Returns examples in input order. The caller should pass complete
     * customer maps (merge onto {@link com.example.churn.scoring.ChurnScorer#defaultCustomer()}
     * first) so every row parses and the output stays aligned 1:1 with the input.
     * If Tribuo drops any row (e.g. an unparseable numeric), the returned list is
     * shorter than the input — callers must detect this and fall back to scoring
     * row-by-row.
     */
    public List<Example<Label>> examplesFromCustomers(List<Map<String, Object>> customers)
            throws IOException {
        List<String> columns = new ArrayList<>();
        columns.addAll(Schema.NUMERIC_FIELDS);
        columns.addAll(Schema.CATEGORICAL_FIELDS);
        columns.add(Schema.TARGET);

        StringBuilder sb = new StringBuilder();
        sb.append(String.join(",", columns)).append('\n');
        for (Map<String, Object> customer : customers) {
            Map<String, Object> c = new LinkedHashMap<>(customer);
            c.putAll(Features.derive(customer)); // add numAddons / avgMonthlySpend
            for (int i = 0; i < columns.size(); i++) {
                String col = columns.get(i);
                if (i > 0) {
                    sb.append(',');
                }
                Object v = Schema.TARGET.equals(col)
                        ? c.getOrDefault(col, Schema.STAY_LABEL)
                        : c.get(col);
                sb.append(csvCell(v));
            }
            sb.append('\n');
        }

        Path tmp = Files.createTempFile("churn-batch-", ".csv");
        try {
            Files.writeString(tmp, sb.toString());
            MutableDataset<Label> ds = new MutableDataset<>(source(tmp));
            List<Example<Label>> examples = new ArrayList<>(ds.size());
            for (Example<Label> ex : ds) {
                examples.add(ex);
            }
            return examples;
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    private static String csvCell(Object v) {
        if (v == null) {
            return "";
        }
        String s = String.valueOf(v);
        if (s.contains(",") || s.contains("\"")) {
            return '"' + s.replace("\"", "\"\"") + '"';
        }
        return s;
    }
}
