package org.example.captcha;

import ai.onnxruntime.OrtEnvironment;
import android.app.Activity;
import android.app.Instrumentation;
import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import org.json.JSONArray;
import org.json.JSONObject;

/** Checks both packaged models through the activity's benchmark path. */
public final class SmokeInstrumentation extends Instrumentation {
    private String benchmark;
    private String variant;

    @Override public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        if (arguments != null) {
            benchmark = arguments.getString("benchmark");
            variant = arguments.getString("variant");
        }
        start();
    }

    @Override public void onStart() {
        Bundle result = new Bundle();
        MainActivity activity = null;
        int status = Activity.RESULT_CANCELED;
        try {
            JSONObject report;
            if (benchmark == null) {
                Intent intent = new Intent(getTargetContext(), MainActivity.class);
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                activity = (MainActivity) startActivitySync(intent);
                report = validate(activity);
            } else {
                report = Hw2Benchmark.run(getTargetContext(), benchmark, variant);
            }
            result.putString("report", report.toString());
            status = Activity.RESULT_OK;
        } catch (Exception | AssertionError | LinkageError error) {
            result.putString("stream", Log.getStackTraceString(error));
        } finally {
            if (activity != null) {
                runOnMainSync(activity::finish);
            }
        }
        finish(status, result);
    }

    private JSONObject validate(MainActivity activity) throws Exception {
        JSONArray samples;
        try (InputStream source = activity.getAssets().open("validation.json");
             ByteArrayOutputStream data = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int count;
            while ((count = source.read(buffer)) != -1) {
                data.write(buffer, 0, count);
            }
            samples = new JSONObject(new String(data.toByteArray(), StandardCharsets.UTF_8))
                    .getJSONArray("samples");
        }

        JSONArray verified = new JSONArray();
        for (int i = 0; i < samples.length(); i++) {
            JSONObject sample = samples.getJSONObject(i);
            if (!sample.has("asset")) {
                continue;
            }
            String name = sample.getString("asset");
            int sampleNumber = Integer.parseInt(name.substring("sample_".length()));
            JSONObject row = new JSONObject().put("sample", name);
            for (MainActivity.BenchmarkResult outcome : activity.benchmark(sampleNumber)) {
                String variant = outcome.modelName.equals("captcha_fp32.onnx") ? "fp32" : "int8";
                String expected = sample.getString(variant);
                if (!expected.equals(outcome.prediction)) {
                    throw new AssertionError(name + " " + variant + " expected [" + expected
                            + "] but got [" + outcome.prediction + "]");
                }
                row.put(variant, new JSONObject()
                        .put("text", outcome.prediction)
                        .put("bytes", outcome.bytes)
                        .put("p50_ms", outcome.medianMs)
                        .put("p95_ms", outcome.p95Ms));
            }
            if (!row.has("fp32") || !row.has("int8")) {
                throw new AssertionError("Expected both models for " + name);
            }
            verified.put(row);
        }
        if (verified.length() != 5) {
            throw new AssertionError("Expected 5 fixtures, got " + verified.length());
        }
        return new JSONObject()
                .put("device_model", Build.MODEL)
                .put("android_api", Build.VERSION.SDK_INT)
                .put("abi", Build.SUPPORTED_ABIS[0])
                .put("onnxruntime", OrtEnvironment.getEnvironment().getVersion())
                .put("threads", MainActivity.THREADS)
                .put("warmup_runs_per_sample", MainActivity.WARMUP_RUNS)
                .put("measured_runs_per_sample", MainActivity.MEASURED_RUNS)
                .put("verified_samples", verified);
    }
}
