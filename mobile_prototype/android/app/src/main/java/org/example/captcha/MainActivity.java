package org.example.captcha;

import android.app.Activity;
import android.os.Bundle;
import android.graphics.BitmapFactory;
import android.widget.*;
import ai.onnxruntime.*;
import org.json.*;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

/** Offline fixture runner. No network permissions or uploaded images. */
public class MainActivity extends Activity {
    static final int THREADS = 2;
    static final int WARMUP_RUNS = 3;
    static final int MEASURED_RUNS = 20;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private TextView output;
    private Button run;
    private ImageView picture;
    private int selected = 0;

    private byte[] asset(String name) throws IOException {
        try (InputStream input = getAssets().open(name); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int n;
            while ((n = input.read(buffer)) != -1) out.write(buffer, 0, n);
            return out.toByteArray();
        }
    }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(32, 48, 32, 24);
        TextView title = new TextView(this);
        title.setText("CRNN: FP32 / частичный INT8\nОфлайн-прототип. Время относится к этому устройству/эмулятору.");
        layout.addView(title);
        picture = new ImageView(this);
        picture.setAdjustViewBounds(true);
        layout.addView(picture, new LinearLayout.LayoutParams(-1, 240));
        Button next = new Button(this);
        next.setText("Следующий пример");
        next.setOnClickListener(v -> { selected = (selected + 1) % 5; showImage(); });
        layout.addView(next);
        run = new Button(this);
        run.setText("Сравнить FP32 и INT8");
        layout.addView(run);
        output = new TextView(this);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(output);
        layout.addView(scroll);
        setContentView(layout);
        showImage();
        run.setOnClickListener(v -> {
            final int sample = selected;
            run.setEnabled(false);
            next.setEnabled(false);
            output.setText("Загрузка моделей и прогрев…");
            worker.execute(() -> {
                String result;
                try { result = compare(sample); }
                catch (Exception | LinkageError e) { result = "Ошибка: " + e; }
                final String text = result;
                runOnUiThread(() -> { if (!isDestroyed()) { output.setText(text); run.setEnabled(true); next.setEnabled(true); } });
            });
        });
    }

    private void showImage() {
        try {
            byte[] data = asset("sample_" + selected + ".png");
            picture.setImageBitmap(BitmapFactory.decodeByteArray(data, 0, data.length));
            if (output != null) output.setText("Пример " + (selected + 1));
        } catch (Exception e) { output.setText(e.toString()); }
    }

    private String decode(float[][][] logits, JSONArray alphabet) throws JSONException {
        StringBuilder text = new StringBuilder();
        int previous = -1;
        for (float[][] step : logits) {
            int best = 0;
            for (int c = 1; c < step[0].length; c++) if (step[0][c] > step[0][best]) best = c;
            if (best != 0 && best != previous) text.append(alphabet.getString(best - 1));
            previous = best;
        }
        return text.toString();
    }

    private String compare(int sample) throws Exception {
        StringBuilder report = new StringBuilder(String.format(Locale.ROOT,
                "Пример %d\nCPU, %d потока. Прогревов %d, повторов %d.\n\n",
                sample + 1, THREADS, WARMUP_RUNS, MEASURED_RUNS));
        for (BenchmarkResult result : benchmark(sample)) {
            report.append(String.format(Locale.ROOT, "%s\n%s\n%.2f МБ, медиана %.1f мс, p95 %.1f мс\n\n",
                    result.modelName, result.prediction, result.bytes / 1e6, result.medianMs, result.p95Ms));
        }
        report.append("Время инференса на подготовленном тензоре.");
        return report.toString();
    }

    List<BenchmarkResult> benchmark(int sample) throws Exception {
        JSONObject cfg = new JSONObject(new String(asset("config.json"), StandardCharsets.UTF_8));
        JSONArray alphabet = cfg.getJSONArray("alphabet");
        FloatBuffer values = ByteBuffer.wrap(asset("sample_" + sample + ".bin")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        List<BenchmarkResult> results = new ArrayList<>();
        try (OnnxTensor input = OnnxTensor.createTensor(env, values, new long[]{1, 3, cfg.getInt("image_height"), cfg.getInt("image_width")})) {
            for (String name : new String[]{"captcha_fp32.onnx", "captcha_int8.onnx"}) {
                byte[] model = asset(name);
                try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
                    options.setIntraOpNumThreads(THREADS);
                    try (OrtSession session = env.createSession(model, options)) {
                        Map<String, OnnxTensor> inputs = Collections.singletonMap("image", input);
                        for (int i = 0; i < WARMUP_RUNS; i++) {
                            try (OrtSession.Result ignored = session.run(inputs)) { }
                        }
                        double[] times = new double[MEASURED_RUNS];
                        String prediction = "";
                        for (int i = 0; i < times.length; i++) {
                            long start = System.nanoTime();
                            try (OrtSession.Result result = session.run(inputs)) {
                                times[i] = (System.nanoTime() - start) / 1e6;
                                if (i == 0) prediction = decode((float[][][]) result.get(0).getValue(), alphabet);
                            }
                        }
                        Arrays.sort(times);
                        double median = (times[(times.length - 1) / 2] + times[times.length / 2]) / 2;
                        double p95 = times[(int) Math.ceil(0.95 * times.length) - 1];
                        results.add(new BenchmarkResult(name, prediction, model.length, median, p95));
                    }
                }
            }
        }
        return results;
    }

    static final class BenchmarkResult {
        final String modelName;
        final String prediction;
        final int bytes;
        final double medianMs;
        final double p95Ms;

        BenchmarkResult(String modelName, String prediction, int bytes, double medianMs, double p95Ms) {
            this.modelName = modelName;
            this.prediction = prediction;
            this.bytes = bytes;
            this.medianMs = medianMs;
            this.p95Ms = p95Ms;
        }
    }

    @Override protected void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }
}
