package io.github.akram364.almaher;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Locale;

/**
 * Voice tasmee on Android. The web app's own speech recognition (Web Speech API) does not
 * exist inside Android's WebView, so the phone's speech recogniser does the listening and
 * passes the text to the page through the same calls the web app already expects:
 * nativeState(), nativeSpeech(), nativeLevel() and nativeReady().
 *
 * Android's recogniser stops after each pause, so it is restarted until the user presses stop,
 * and the text of every round is joined into one running transcript.
 * All methods run on the main thread.
 */
final class SpeechBridge implements RecognitionListener {

    interface Js { void run(String script); }

    static final int PERMISSION_REQUEST = 41;
    private static final String LANG = "ar-SA";
    private static final int MAX_ERRORS = 4;

    private final Activity activity;
    private final Js js;
    private final Handler handler = new Handler(Looper.getMainLooper());

    private SpeechRecognizer recognizer;
    private boolean active;        // the user wants us to listen
    private boolean stopping;      // waiting for the last results after "stop"
    private boolean announced;     // told the page that listening started
    private boolean startAfterPermission;
    private String finals = "";
    private String partial = "";
    private int errors;
    private long lastLevel;

    SpeechBridge(Activity activity, Js js) {
        this.activity = activity;
        this.js = js;
    }

    boolean available() {
        return SpeechRecognizer.isRecognitionAvailable(activity);
    }

    /** A command from the page: {"cmd":"start"} or {"cmd":"stop"}. */
    void onMessage(String data) {
        String cmd = "";
        try {
            cmd = new JSONObject(data).optString("cmd");
        } catch (Exception ignored) {
        }
        if ("start".equals(cmd)) start();
        else if ("stop".equals(cmd)) stop();
    }

    void start() {
        if (active) return;
        if (!available()) {
            state("error", activity.getString(R.string.no_recognizer));
            return;
        }
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            startAfterPermission = true;
            activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, PERMISSION_REQUEST);
            return;
        }
        begin();
    }

    void onPermissionResult(boolean granted) {
        if (!startAfterPermission) return;
        startAfterPermission = false;
        if (granted) begin();
        else state("denied", null);
    }

    void stop() {
        if (!active) return;
        active = false;
        stopping = true;
        handler.removeCallbacksAndMessages(null);
        state("finishing", null);
        try {
            if (recognizer != null) recognizer.stopListening();
        } catch (Exception ignored) {
        }
        handler.postDelayed(this::finishStop, 1500);
    }

    /** Stop at once, e.g. when the app goes to the background (no listening in the background). */
    void pause() {
        if (!active && !stopping) return;
        active = false;
        stopping = false;
        handler.removeCallbacksAndMessages(null);
        cancelRecognizer();
        state("idle", null);
    }

    void destroy() {
        active = false;
        stopping = false;
        handler.removeCallbacksAndMessages(null);
        if (recognizer != null) {
            try {
                recognizer.destroy();
            } catch (Exception ignored) {
            }
            recognizer = null;
        }
    }

    private void begin() {
        active = true;
        stopping = false;
        announced = false;
        finals = "";
        partial = "";
        errors = 0;
        listen();
    }

    private void listen() {
        if (!active) return;
        if (recognizer == null) {
            recognizer = SpeechRecognizer.createSpeechRecognizer(activity);
            recognizer.setRecognitionListener(this);
        }
        Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE, LANG);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, LANG);
        i.putExtra(RecognizerIntent.EXTRA_ONLY_RETURN_LANGUAGE_PREFERENCE, true);
        i.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        i.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
        i.putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.getPackageName());
        // Ask for longer pauses before a round ends (not every phone honours these).
        i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 4000L);
        i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 4000L);
        i.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 15000L);
        try {
            recognizer.startListening(i);
        } catch (Exception e) {
            retryOrFail(R.string.speech_failed);
        }
    }

    private void finishStop() {
        if (!stopping) return;
        stopping = false;
        handler.removeCallbacksAndMessages(null);
        cancelRecognizer();
        state("idle", null);
    }

    private void cancelRecognizer() {
        try {
            if (recognizer != null) recognizer.cancel();
        } catch (Exception ignored) {
        }
    }

    private void retryOrFail(int messageRes) {
        errors++;
        cancelRecognizer();
        if (errors >= MAX_ERRORS) {
            active = false;
            state("error", activity.getString(messageRes));
            return;
        }
        handler.postDelayed(this::listen, 400L * errors);
    }

    private void commitPartial() {
        if (!partial.isEmpty()) {
            finals = join(finals, partial);
            partial = "";
        }
    }

    private void emit() {
        js.run("window.nativeSpeech&&window.nativeSpeech(" + JSONObject.quote(join(finals, partial)) + ")");
    }

    private void state(String st, String msg) {
        js.run("window.nativeState&&window.nativeState(" + JSONObject.quote(st) + ","
                + (msg == null ? "''" : JSONObject.quote(msg)) + ")");
    }

    private static String join(String a, String b) {
        a = a == null ? "" : a.trim();
        b = b == null ? "" : b.trim();
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;
        return a + " " + b;
    }

    private static String best(Bundle b) {
        if (b == null) return "";
        ArrayList<String> list = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
        return list == null || list.isEmpty() || list.get(0) == null ? "" : list.get(0).trim();
    }

    // ---- RecognitionListener ----

    @Override
    public void onReadyForSpeech(Bundle params) {
        if (active && !announced) {
            announced = true;
            state("listening", null);
        }
    }

    @Override
    public void onBeginningOfSpeech() {
    }

    @Override
    public void onRmsChanged(float db) {
        if (!active) return;
        long now = SystemClock.uptimeMillis();
        if (now - lastLevel < 90) return;
        lastLevel = now;
        float level = Math.max(0f, Math.min(1f, (db + 2f) / 12f)) * 0.24f;
        js.run(String.format(Locale.ROOT, "window.nativeLevel&&window.nativeLevel(%.4f,0)", level));
    }

    @Override
    public void onBufferReceived(byte[] buffer) {
    }

    @Override
    public void onEndOfSpeech() {
    }

    @Override
    public void onError(int error) {
        if (stopping) {
            commitPartial();
            emit();
            finishStop();
            return;
        }
        if (!active) return;
        switch (error) {
            case SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS:
                active = false;
                cancelRecognizer();
                state("denied", null);
                return;
            case SpeechRecognizer.ERROR_NO_MATCH:
            case SpeechRecognizer.ERROR_SPEECH_TIMEOUT:
                // A pause in the recitation: keep what was heard and listen again.
                commitPartial();
                emit();
                handler.postDelayed(this::listen, 60);
                return;
            case 12: // ERROR_LANGUAGE_NOT_SUPPORTED (Android 12+)
            case 13: // ERROR_LANGUAGE_UNAVAILABLE (Android 12+)
                active = false;
                cancelRecognizer();
                state("error", activity.getString(R.string.arabic_unavailable));
                return;
            default:
                commitPartial();
                retryOrFail(R.string.speech_failed);
        }
    }

    @Override
    public void onResults(Bundle results) {
        String text = best(results);
        partial = "";
        if (!text.isEmpty()) finals = join(finals, text);
        errors = 0;
        emit();
        if (stopping) {
            finishStop();
        } else if (active) {
            handler.postDelayed(this::listen, 60);
        }
    }

    @Override
    public void onPartialResults(Bundle partialResults) {
        String text = best(partialResults);
        if (text.isEmpty()) return;
        partial = text;
        emit();
    }

    @Override
    public void onEvent(int eventType, Bundle params) {
    }
}
