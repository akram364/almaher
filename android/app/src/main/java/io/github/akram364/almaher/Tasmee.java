package io.github.akram364.almaher;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.view.Gravity;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.util.Locale;

/**
 * Chooses how voice tasmee listens: the on-device Quran recitation model (default where the
 * phone can run it) or Google's speech recognition. The page only sees one microphone.
 * A long press on the microphone button opens the choice again.
 */
final class Tasmee {

    static final String ENGINE_QURAN = "quran";
    static final String ENGINE_GOOGLE = "google";
    private static final String PREF_ENGINE = "tasmee_engine";

    private final Activity activity;
    private final SpeechBridge.Js js;
    private final SpeechBridge google;
    private final QuranEngine quran;
    private final ModelStore models;
    private final SharedPreferences prefs;

    private boolean startAfterPermission;
    private String active;          // engine currently listening
    private AlertDialog progressDialog;
    private ProgressBar progressBar;
    private TextView progressText;

    Tasmee(Activity activity, SpeechBridge.Js js) {
        this.activity = activity;
        this.js = js;
        this.google = new SpeechBridge(activity, js);
        this.models = new ModelStore(activity);
        this.prefs = activity.getSharedPreferences("tasmee", Activity.MODE_PRIVATE);
        this.quran = new QuranEngine(new QuranEngine.Listener() {
            @Override
            public void onState(String state, String message) {
                if ("idle".equals(state) || "error".equals(state)) active = null;
                Tasmee.this.state(state, message);
            }

            @Override
            public void onText(String text) {
                js.run("window.nativeSpeech&&window.nativeSpeech(" + JSONObject.quote(text) + ")");
            }

            @Override
            public void onLevel(float rms, float lag) {
                js.run(String.format(Locale.ROOT, "window.nativeLevel&&window.nativeLevel(%.4f,%.2f)", rms, lag));
            }
        });
    }

    boolean available() {
        return QuranWhisper.deviceSupported() || google.available();
    }

    private boolean quranPossible() {
        return QuranWhisper.deviceSupported();
    }

    private String engine() {
        String e = prefs.getString(PREF_ENGINE, null);
        if (!quranPossible()) return ENGINE_GOOGLE;
        return e;
    }

    /** {"cmd":"start"} / {"cmd":"stop"} from the page. */
    void onMessage(String data) {
        String cmd = "";
        try {
            cmd = new JSONObject(data).optString("cmd");
        } catch (Exception ignored) {
        }
        if ("start".equals(cmd)) start();
        else if ("stop".equals(cmd)) stop();
    }

    private void start() {
        if (ENGINE_GOOGLE.equals(active) && !google.busy()) active = null;
        if (ENGINE_QURAN.equals(active) && !quran.isRunning()) active = null;
        if (active != null) return;
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            startAfterPermission = true;
            activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, SpeechBridge.PERMISSION_REQUEST);
            return;
        }
        go();
    }

    void onPermissionResult(boolean granted) {
        if (!startAfterPermission) return;
        startAfterPermission = false;
        if (granted) go();
        else state("denied", null);
    }

    private void go() {
        String e = engine();
        if (e == null) {
            askFirstTime();
            return;
        }
        if (ENGINE_QURAN.equals(e)) {
            if (!models.ready()) {
                confirmDownload();
                return;
            }
            active = ENGINE_QURAN;
            quran.start(models.file());
        } else {
            active = ENGINE_GOOGLE;
            google.start();
        }
    }

    private void stop() {
        if (ENGINE_QURAN.equals(active)) quran.stop();
        else if (ENGINE_GOOGLE.equals(active)) {
            google.stop();
            active = null;
        }
    }

    /** The app is going to the background: never keep the microphone on. */
    void pause() {
        google.pause();
        if (quran.isRunning()) quran.cancel();
        if (ENGINE_GOOGLE.equals(active)) active = null;
    }

    void destroy() {
        google.destroy();
        quran.release();
        models.cancel();
    }

    // ---- choices and download ----

    private AlertDialog.Builder dialog() {
        return new AlertDialog.Builder(activity, android.R.style.Theme_DeviceDefault_Light_Dialog_Alert);
    }

    private void askFirstTime() {
        dialog()
                .setTitle("التسميع بالصوت")
                .setMessage("نموذج التلاوة يفهم القرآن أدق ويشتغل بلا إنترنت، ويحتاج تنزيل "
                        + ModelStore.sizeMb() + " ميغا مرة وحدة (يُفضّل على Wi-Fi).\n\n"
                        + "تكدر تبدّل بعدين بضغطة طويلة على زر المايك.")
                .setPositiveButton("نموذج التلاوة", (d, w) -> {
                    prefs.edit().putString(PREF_ENGINE, ENGINE_QURAN).apply();
                    go();
                })
                .setNegativeButton("Google", (d, w) -> {
                    prefs.edit().putString(PREF_ENGINE, ENGINE_GOOGLE).apply();
                    go();
                })
                .setOnCancelListener(d -> state("idle", null))
                .show();
    }

    private void confirmDownload() {
        dialog()
                .setTitle("تنزيل نموذج التلاوة")
                .setMessage("حجمه " + ModelStore.sizeMb() + " ميغا وينزل مرة وحدة فقط. يُفضّل تكون على Wi-Fi.")
                .setPositiveButton("نزّل", (d, w) -> startDownload())
                .setNegativeButton("استعمل Google", (d, w) -> {
                    prefs.edit().putString(PREF_ENGINE, ENGINE_GOOGLE).apply();
                    go();
                })
                .setOnCancelListener(d -> state("idle", null))
                .show();
    }

    private void startDownload() {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        int pad = Math.round(20 * activity.getResources().getDisplayMetrics().density);
        box.setPadding(pad, pad, pad, pad / 2);
        progressBar = new ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressText = new TextView(activity);
        progressText.setGravity(Gravity.CENTER);
        progressText.setText("جارٍ التنزيل… 0٪");
        box.addView(progressBar);
        box.addView(progressText);
        progressDialog = dialog()
                .setTitle("تنزيل نموذج التلاوة")
                .setView(box)
                .setCancelable(false)
                .setNegativeButton("إلغاء", (d, w) -> {
                    models.cancel();
                    state("idle", null);
                })
                .show();
        state("loading", null);
        models.download(new ModelStore.Callback() {
            @Override
            public void onProgress(long done, long total) {
                int pct = (int) Math.min(100, done * 100 / Math.max(1, total));
                if (progressBar != null) progressBar.setProgress(pct);
                if (progressText != null) progressText.setText(String.format(new Locale("ar"),
                        "جارٍ التنزيل… %d٪ من %d ميغا", pct, ModelStore.sizeMb()));
            }

            @Override
            public void onDone() {
                dismissProgress();
                Toast.makeText(activity, "نزل نموذج التلاوة ✓", Toast.LENGTH_SHORT).show();
                go();
            }

            @Override
            public void onError(String message) {
                dismissProgress();
                state("error", message);
            }
        });
    }

    private void dismissProgress() {
        if (progressDialog != null) {
            try {
                progressDialog.dismiss();
            } catch (Exception ignored) {
            }
        }
        progressDialog = null;
        progressBar = null;
        progressText = null;
    }

    /** Long press on the microphone: choose the listening engine. */
    void chooseEngine() {
        if (!quranPossible()) {
            Toast.makeText(activity, "هاتفك يستعمل تعرّف Google على الكلام؛ نموذج التلاوة يحتاج هاتف أحدث", Toast.LENGTH_LONG).show();
            return;
        }
        String cur = engine();
        String[] items = {
                "نموذج التلاوة (بلا إنترنت)" + (models.ready() ? "" : " — ينزل " + ModelStore.sizeMb() + " ميغا"),
                "Google (يحتاج إنترنت)"};
        int checked = ENGINE_GOOGLE.equals(cur) ? 1 : ENGINE_QURAN.equals(cur) ? 0 : -1;
        dialog()
                .setTitle("محرّك التسميع")
                .setSingleChoiceItems(items, checked, (d, which) -> {
                    if (active != null) stop();
                    prefs.edit().putString(PREF_ENGINE, which == 0 ? ENGINE_QURAN : ENGINE_GOOGLE).apply();
                    d.dismiss();
                    Toast.makeText(activity, which == 0 ? "صار التسميع بنموذج التلاوة" : "صار التسميع بـ Google",
                            Toast.LENGTH_SHORT).show();
                })
                .show();
    }

    private void state(String st, String msg) {
        js.run("window.nativeState&&window.nativeState(" + JSONObject.quote(st) + ","
                + (msg == null ? "''" : JSONObject.quote(msg)) + ")");
    }
}
