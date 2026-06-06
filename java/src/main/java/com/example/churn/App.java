package com.example.churn;

import com.example.churn.api.ApiServer;
import com.example.churn.cli.PredictRunner;
import com.example.churn.cli.TrainRunner;
import com.example.churn.data.SampleData;

import java.nio.file.Paths;

/**
 * Entry point. Dispatches one of four commands (defaults to {@code serve}, which
 * opens the web dashboard and trains a model first if none exists yet):
 *
 * <pre>
 *   serve    (PORT env var, default 8080)   ← default; launches the web UI
 *   train    --data &lt;csv&gt; [--out &lt;dir&gt;]
 *   predict  [--model &lt;file&gt;] [--json &lt;customer-json&gt;]
 *   gen      [--out &lt;csv&gt;]                   write a synthetic sample dataset
 * </pre>
 */
public final class App {

    public static void main(String[] args) throws Exception {
        // Quiet Tribuo's per-model INFO logging (java.util.logging) for clean output.
        java.util.logging.Logger.getLogger("org.tribuo")
                .setLevel(java.util.logging.Level.WARNING);

        // Default to `serve` so simply running the app (e.g. the Run button in an
        // IDE) opens the web UI — it auto-trains a model first if none exists.
        String cmd = args.length > 0 ? args[0] : "serve";
        String[] rest = args.length > 1
                ? java.util.Arrays.copyOfRange(args, 1, args.length)
                : new String[0];
        switch (cmd) {
            case "gen":
                String out = arg(rest, "--out", "data/WA_Fn-UseC_-Telco-Customer-Churn.csv");
                SampleData.generate(Paths.get(out));
                System.out.println("Wrote synthetic dataset -> " + out);
                break;
            case "train":
                TrainRunner.run(rest);
                break;
            case "predict":
                PredictRunner.run(rest);
                break;
            case "serve":
                ApiServer.start(rest);
                break;
            default:
                System.out.println("usage: <serve|train|predict|gen> [options]   (default: serve)");
                System.out.println("  serve   (PORT env var, default 8080)   launch the web dashboard (auto-trains if needed)");
                System.out.println("  train   --data <csv> [--out <dir>]");
                System.out.println("  predict [--model <file>] [--json <customer-json>]");
                System.out.println("  gen     [--out <csv>]                   write a synthetic sample dataset");
        }
    }

    /** Return the value following {@code flag} in {@code args}, else {@code def}. */
    public static String arg(String[] args, String flag, String def) {
        for (int i = 0; i < args.length - 1; i++) {
            if (flag.equals(args[i])) {
                return args[i + 1];
            }
        }
        return def;
    }

    private App() {
    }
}
