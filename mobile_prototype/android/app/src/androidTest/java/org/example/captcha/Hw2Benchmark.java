package org.example.captcha;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import android.content.Context;
import android.os.Build;
import android.os.Debug;
import android.os.Process;
import android.os.SystemClock;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Repeated latency trials and one-session PSS measurements for HW2. */
final class Hw2Benchmark implements AutoCloseable {
    private static final String[] VARIANTS = {"fp32", "int8"};
    private static final int FIXTURES = 5;
    private static final int ROUNDS = 6;
    private static final int WARMUP = 8;
    private static final int TRIALS = 20;
    private static final int INTER_OP_THREADS = 1;
    private static final int PSS_SAMPLES = 5;
    private static final int PSS_SPACING_MS = 100;

    private final Context context;
    private final OrtEnvironment environment;
    private final OnnxTensor[] inputs = new OnnxTensor[FIXTURES];

    private Hw2Benchmark(Context context) {
        this.context = context;
        this.environment = OrtEnvironment.getEnvironment();
    }

    static JSONObject run(Context context, String phase, String variant) throws Exception {
        try (Hw2Benchmark benchmark = new Hw2Benchmark(context)) {
            benchmark.loadInputs();
            if ("latency".equals(phase)) {
                return benchmark.latency();
            }
            if ("memory".equals(phase) && Arrays.asList(VARIANTS).contains(variant)) {
                return benchmark.memory(variant);
            }
            throw new IllegalArgumentException("Expected benchmark=latency or benchmark=memory with variant=fp32|int8");
        }
    }

    private static void copy(InputStream input, OutputStream output) throws IOException {
        byte[] buffer = new byte[8192];
        int count;
        while ((count = input.read(buffer)) != -1) {
            output.write(buffer, 0, count);
        }
    }

    private byte[] asset(String name) throws IOException {
        try (InputStream source = context.getAssets().open(name);
             ByteArrayOutputStream target = new ByteArrayOutputStream()) {
            copy(source, target);
            return target.toByteArray();
        }
    }

    private void loadInputs() throws IOException, JSONException, OrtException {
        JSONObject config = new JSONObject(new String(asset("config.json"), StandardCharsets.UTF_8));
        long[] shape = {1, 3, config.getInt("image_height"), config.getInt("image_width")};
        for (int fixture = 0; fixture < FIXTURES; fixture++) {
            ByteBuffer data = ByteBuffer.wrap(asset("sample_" + fixture + ".bin"))
                    .order(ByteOrder.LITTLE_ENDIAN);
            inputs[fixture] = OnnxTensor.createTensor(environment, data.asFloatBuffer(), shape);
        }
    }

    // Load native sessions by path so the two variants need identical Java
    // staging buffers, rather than holding full model-sized byte arrays.
    private File stageModel(String variant) throws IOException {
        File model = File.createTempFile("hw2-" + variant + "-", ".onnx", context.getCacheDir());
        try (InputStream source = context.getAssets().open("captcha_" + variant + ".onnx");
             FileOutputStream target = new FileOutputStream(model)) {
            copy(source, target);
        } catch (IOException failure) {
            model.delete();
            throw failure;
        }
        return model;
    }

    private static void configure(OrtSession.SessionOptions options) throws OrtException {
        options.setIntraOpNumThreads(MainActivity.THREADS);
        options.setInterOpNumThreads(INTER_OP_THREADS);
    }

    private JSONObject metadata(String phase) throws JSONException {
        return new JSONObject()
                .put("phase", phase)
                .put("android_api", Build.VERSION.SDK_INT)
                .put("abi", Build.SUPPORTED_ABIS[0])
                .put("device_model", Build.MODEL)
                .put("onnxruntime", environment.getVersion())
                .put("execution_provider", "CPUExecutionProvider")
                .put("intra_op_threads", MainActivity.THREADS)
                .put("inter_op_threads", INTER_OP_THREADS)
                .put("batch_size", 1)
                .put("fixture_count", FIXTURES)
                .put("warmup_runs_per_fixture", WARMUP);
    }

    private JSONObject latency() throws IOException, OrtException, JSONException {
        int perBlock = FIXTURES * TRIALS;
        double[][] pooled = new double[VARIANTS.length][ROUNDS * perBlock];
        JSONArray rounds = new JSONArray();
        File[] files = new File[VARIANTS.length];
        try {
            for (int variant = 0; variant < VARIANTS.length; variant++) {
                files[variant] = stageModel(VARIANTS[variant]);
            }
            for (int round = 0; round < ROUNDS; round++) {
                // AB/BA counterbalances which model runs first. Both models
                // see the same tensor order for each pair; rotate it per pair.
                int first = round % VARIANTS.length;
                JSONArray order = new JSONArray();
                JSONArray fixtures = new JSONArray();
                for (int fixture = 0; fixture < FIXTURES; fixture++) {
                    fixtures.put("sample_" + ((fixture + round) % FIXTURES));
                }
                JSONObject pair = new JSONObject()
                        .put("round", round + 1).put("order", order).put("fixtures", fixtures);
                for (int step = 0; step < VARIANTS.length; step++) {
                    int variant = (first + step) % VARIANTS.length;
                    order.put(VARIANTS[variant]);
                    double[] times = measureBlock(files[variant], round);
                    pair.put(VARIANTS[variant], summarize(times));
                    System.arraycopy(times, 0, pooled[variant], round * perBlock, perBlock);
                }
                rounds.put(pair);
            }
            JSONObject variants = new JSONObject();
            for (int variant = 0; variant < VARIANTS.length; variant++) {
                variants.put(VARIANTS[variant], summarize(pooled[variant])
                        .put("model_bytes", files[variant].length())
                        .put("samples_ms", asJson(pooled[variant])));
            }
            return metadata("latency")
                    .put("timed_runs_per_fixture_per_round", TRIALS)
                    .put("quantile", "nearest-rank: sorted[ceil(q*n)-1]")
                    .put("rounds", rounds)
                    .put("variants", variants);
        } finally {
            for (File file : files) {
                if (file != null) {
                    file.delete();
                }
            }
        }
    }

    private double[] measureBlock(File model, int shift) throws OrtException {
        double[] times = new double[FIXTURES * TRIALS];
        int nextResult = 0;
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            configure(options);
            try (OrtSession session = environment.createSession(model.getAbsolutePath(), options)) {
                for (int fixture = 0; fixture < FIXTURES; fixture++) {
                    OnnxTensor input = inputs[(fixture + shift) % FIXTURES];
                    warm(session, input);
                    for (int trial = 0; trial < TRIALS; trial++) {
                        times[nextResult++] = runTiming(session, input);
                    }
                }
            }
        }
        return times;
    }

    private static double runTiming(OrtSession session, OnnxTensor input) throws OrtException {
        Map<String, OnnxTensor> feed = Collections.singletonMap("image", input);
        long start = SystemClock.elapsedRealtimeNanos();
        try (OrtSession.Result ignored = session.run(feed)) {
            // Read the clock before closing the result. Tensor creation,
            // session creation, result cleanup and decoding are outside the timer.
            return (SystemClock.elapsedRealtimeNanos() - start) / 1e6;
        }
    }

    private static void warm(OrtSession session, OnnxTensor input) throws OrtException {
        for (int pass = 0; pass < WARMUP; pass++) {
            try (OrtSession.Result ignored = session.run(Collections.singletonMap("image", input))) {
                // Identical count and input for both variants.
            }
        }
    }

    private JSONObject memory(String variant) throws IOException, OrtException, JSONException {
        File model = stageModel(variant);
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            configure(options);
            double[] baseline = pssSamples();
            double[] warmed;
            // The caller starts this phase in a fresh app process. The only
            // session alive during the PSS window is the requested variant.
            try (OrtSession session = environment.createSession(model.getAbsolutePath(), options)) {
                for (OnnxTensor input : inputs) {
                    warm(session, input);
                }
                warmed = pssSamples();
            }
            double baselineMedian = percentile(sorted(baseline), 0.5);
            double warmMedian = percentile(sorted(warmed), 0.5);
            return metadata("memory")
                    .put("variant", variant).put("pid", Process.myPid())
                    .put("model_bytes", model.length())
                    .put("pss_sampling_interval_ms", PSS_SPACING_MS)
                    .put("baseline_pss_kib", asJson(baseline)).put("warm_pss_kib", asJson(warmed))
                    .put("baseline_pss_median_kib", baselineMedian)
                    .put("warm_pss_median_kib", warmMedian)
                    .put("pss_delta_median_kib", warmMedian - baselineMedian);
        } finally {
            model.delete();
        }
    }

    private static double[] pssSamples() {
        double[] samples = new double[PSS_SAMPLES];
        for (int sample = 0; sample < samples.length; sample++) {
            SystemClock.sleep(PSS_SPACING_MS);
            samples[sample] = Debug.getPss();
            if (samples[sample] <= 0) {
                throw new IllegalStateException("Android process PSS unavailable");
            }
        }
        return samples;
    }

    private static JSONObject summarize(double[] values) throws JSONException {
        double[] ordered = sorted(values);
        double mean = Arrays.stream(ordered).average().orElseThrow(IllegalArgumentException::new);
        return new JSONObject()
                .put("count", ordered.length)
                .put("p50_ms", percentile(ordered, 0.5))
                .put("p95_ms", percentile(ordered, 0.95))
                .put("p99_ms", percentile(ordered, 0.99))
                .put("mean_ms", mean)
                .put("serial_inferences_per_second", 1000 / mean);
    }

    private static double[] sorted(double[] values) {
        double[] ordered = values.clone();
        Arrays.sort(ordered);
        return ordered;
    }

    private static double percentile(double[] ordered, double quantile) {
        return ordered[(int) Math.ceil(quantile * ordered.length) - 1];
    }

    private static JSONArray asJson(double[] values) throws JSONException {
        JSONArray array = new JSONArray();
        for (double value : values) {
            array.put(value);
        }
        return array;
    }

    @Override public void close() {
        for (OnnxTensor input : inputs) {
            if (input != null) {
                input.close();
            }
        }
    }
}
