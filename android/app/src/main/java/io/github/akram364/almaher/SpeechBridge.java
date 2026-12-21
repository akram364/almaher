package io.github.akram364.almaher;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.media.AudioManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.speech.RecognitionListener;
import android.speech.RecognitionSupport;
import android.speech.RecognitionSupportCallback;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Voice tasmee on Android. The web app's own speech recognition (Web Speech API) does not
 * exist inside Android's WebView, so the phone's speech recogniser does the listening and
 * passes the text to the page through the same calls the web app already expects:
 * nativeState(), nativeSpeech(), nativeLevel() and nativeReady().
 *
 * Speed: when the phone has Arabic for offline speech recognition installed, the on-device
 * recogniser is used (Android 13+), or the online one is asked to prefer it; this answers much
 * faster than going over the internet. Words are sent to the page from the partial results as
 * they are heard, not only at the end of a sentence. The recogniser stops after each pause and is
 * restarted at once until the user presses stop; the text of every round is joined into one
 * running transcript. The recogniser's start/stop beeps are muted while listening, and updates to the
 * page are throttled so the page stays smooth.
 * All methods run on the main thread.
 */
final class SpeechBridge implements RecognitionListener {

    interface Js { void run(String script); }

    static final int PERMISSION_REQUEST = 41;
    private static final String LANG = "ar-SA";
    private static final int MAX_ERRORS = 4;
    private static final long EMIT_EVERY_MS = 60;
    private static final long LEVEL_EVERY_MS = 160;
    /** Sounds muted while listening: the recogniser's beeps play on one of these, depending on the phone. */
    private static final int[] BEEP_STREAMS = {
            AudioManager.STREAM_MUSIC, AudioManager.STREAM_NOTIFICATION, AudioManager.STREAM_SYSTEM};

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
    private boolean useOnDevice;       // Arabic is installed for the on-device recogniser
    private boolean preferOffline = true;
    private boolean roundHeard;        // this listening round produced any text
    private long lastEmit;
    private boolean emitPending;
    private String lastEmitted = "";
    private final AudioManager audio;
    private final boolean[] mutedByUs = new boolean[BEEP_STREAMS.length];
    private final Runnable emitNow = () -> {
        emitPending = false;
        emit(true);
    };
    private final Runnable unmuteLater = this::unmuteBeeps;

    SpeechBridge(Activity activity, Js js) {
        this.activity = activity;
        this.js = js;
        this.audio = (AudioManager) activity.getSystemService(Activity.AUDIO_SERVICE);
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
        prepareThenBegin();
    }

    void onPermissionResult(boolean granted) {
        if (!startAfterPermission) return;
        startAfterPermission = false;
        if (granted) prepareThenBegin();
        else state("denied", null);
    }

    /**
     * Before listening: use the phone's on-device Arabic model when it is installed (no internet,
     * faster). When it isn't, offer once every few days to download it, from inside the app on
     * Android 13+, or through Google's voice settings on older phones. Until it is installed,
     * tasmee keeps working over the internet.
     */
    private void prepareThenBegin() {
        if (useOnDevice) {
            begin();
            return;
        }
        if (Build.VERSION.SDK_INT < 33 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)) {
            if (shouldOffer()) offerSettingsDownload();
            else begin();
            return;
        }
        final SpeechRecognizer probe;
        try {
            probe = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity);
        } catch (Exception e) {
            begin();
            return;
        }
        final boolean[] done = {false};
        final Runnable timeout = () -> {
            if (done[0]) return;
            done[0] = true;
            destroyQuietly(probe);
            begin();
        };
        handler.postDelayed(timeout, 1500);
        try {
            probe.checkRecognitionSupport(recognizerIntent(), activity.getMainExecutor(), new RecognitionSupportCallback() {
                @Override
                public void onSupportResult(RecognitionSupport support) {
                    if (done[0]) return;
                    done[0] = true;
                    handler.removeCallbacks(timeout);
                    if (hasArabic(support.getInstalledOnDeviceLanguages())) {
                        useOnDevice = true;
                        destroyQuietly(probe);
                        begin();
                    } else if (hasArabic(support.getSupportedOnDeviceLanguages())
                            && !hasArabic(support.getPendingOnDeviceLanguages()) && shouldOffer()) {
                        offerInAppDownload(probe);
                    } else {
                        destroyQuietly(probe);
                        begin();
                    }
                }

                @Override
                public void onError(int error) {
                    handler.removeCallbacks(timeout);
                    timeout.run();
                }
            });
        } catch (Exception e) {
            handler.removeCallbacks(timeout);
            timeout.run();
        }
    }

    private static final String PREFS = "tasmee";
    private static final String OFFERED_AT = "offline_arabic_offered_at";
    private static final long OFFER_EVERY_MS = 3L * 24 * 60 * 60 * 1000;

    private boolean shouldOffer() {
        long at = activity.getSharedPreferences(PREFS, Activity.MODE_PRIVATE).getLong(OFFERED_AT, 0);
        return System.currentTimeMillis() - at > OFFER_EVERY_MS;
    }

    private void markOffered() {
        activity.getSharedPreferences(PREFS, Activity.MODE_PRIVATE).edit()
                .putLong(OFFERED_AT, System.currentTimeMillis()).apply();
    }

    private android.app.AlertDialog.Builder dialog() {
        return new android.app.AlertDialog.Builder(activity, android.R.style.Theme_DeviceDefault_Light_Dialog_Alert)
                .setTitle(R.string.offline_title);
    }

    /** Android 13+: the phone downloads Google's Arabic model itself. */
    private void offerInAppDownload(SpeechRecognizer probe) {
        markOffered();
        dialog().setMessage(R.string.offline_message)
                .setPositiveButton(R.string.offline_download, (d, w) -> {
                    try {
                        if (Build.VERSION.SDK_INT >= 33) probe.triggerModelDownload(recognizerIntent());
                        android.widget.Toast.makeText(activity, R.string.offline_started, android.widget.Toast.LENGTH_LONG).show();
                    } catch (Exception e) {
                        openVoiceSettings();
                    }
                    destroyQuietly(probe);
                    begin();
                })
                .setNegativeButton(R.string.offline_later, (d, w) -> {
                    destroyQuietly(probe);
                    begin();
                })
                .setOnCancelListener(d -> {
                    destroyQuietly(probe);
                    state("idle", null);
                })
                .show();
    }

    /** Older phones: Arabic is added in Google's voice settings (offline speech recognition). */
    private void offerSettingsDownload() {
        markOffered();
        dialog().setMessage(R.string.offline_message_settings)
                .setPositiveButton(R.string.offline_open_settings, (d, w) -> {
                    state("idle", null);
                    openVoiceSettings();
                })
                .setNegativeButton(R.string.offline_later, (d, w) -> begin())
                .setOnCancelListener(d -> state("idle", null))
                .show();
    }

    private void openVoiceSettings() {
        Intent[] tries = {
                new Intent().setComponent(new android.content.ComponentName("com.google.android.googlequicksearchbox",
                        "com.google.android.voicesearch.greco3.languagepack.InstallActivity")),
                new Intent("android.settings.VOICE_INPUT_SETTINGS"),
                new Intent(android.provider.Settings.ACTION_SETTINGS)};
        for (Intent i : tries) {
            try {
                activity.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                return;
            } catch (Exception ignored) {
            }
        }
    }

    private static void destroyQuietly(SpeechRecognizer r) {
        try {
            r.destroy();
        } catch (Exception ignored) {
        }
    }

    private static boolean hasArabic(List<String> langs) {
        if (langs == null) return false;
        for (String l : langs) {
            if (l != null && l.toLowerCase(Locale.ROOT).startsWith("ar")) return true;
        }
        return false;
    }

    /** Leave the fast path (on-device / offline) for the usual online recogniser and try again. */
    private boolean dropFastPath() {
        if (useOnDevice) {
            useOnDevice = false;
        } else if (preferOffline) {
            preferOffline = false;
        } else {
            return false;
        }
        if (recognizer != null) {
            try {
                recognizer.destroy();
            } catch (Exception ignored) {
            }
            recognizer = null;
        }
        handler.postDelayed(this::listen, 30);
        return true;
    }

    void stop() {
        if (!active) return;
        active = false;
        stopping = true;
        handler.removeCallbacksAndMessages(null);
        state("finishing", null);
        emit(true);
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
        unmuteBeeps();
        state("idle", null);
    }

    void destroy() {
        active = false;
        stopping = false;
        handler.removeCallbacksAndMessages(null);
        unmuteBeeps();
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
        lastEmitted = "";
        handler.removeCallbacks(unmuteLater);
        muteBeeps();
        listen();
    }

    private void listen() {
        if (!active) return;
        if (recognizer == null) {
            recognizer = useOnDevice && Build.VERSION.SDK_INT >= 33
                    ? SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
                    : SpeechRecognizer.createSpeechRecognizer(activity);
            recognizer.setRecognitionListener(this);
        }
        roundHeard = false;
        try {
            recognizer.startListening(recognizerIntent());
        } catch (Exception e) {
            if (!dropFastPath()) retryOrFail(R.string.speech_failed);
        }
    }

    private Intent recognizerIntent() {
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
        // Use the phone's offline Arabic model when it is installed: much quicker than the internet.
        i.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, useOnDevice || preferOffline);
        return i;
    }

    private void finishStop() {
        if (!stopping) return;
        stopping = false;
        handler.removeCallbacksAndMessages(null);
        cancelRecognizer();
        // Unmute a moment later, so the recogniser's closing beep stays silent too.
        handler.postDelayed(unmuteLater, 700);
        state("idle", null);
    }

    private void muteBeeps() {
        if (audio == null) return;
        for (int k = 0; k < BEEP_STREAMS.length; k++) {
            if (mutedByUs[k]) continue;
            try {
                if (audio.isStreamMute(BEEP_STREAMS[k])) continue;
                audio.adjustStreamVolume(BEEP_STREAMS[k], AudioManager.ADJUST_MUTE, 0);
                mutedByUs[k] = true;
            } catch (Exception ignored) {
                // Some phones don't allow muting a stream (e.g. in Do Not Disturb); the beep stays there.
            }
        }
    }

    private void unmuteBeeps() {
        handler.removeCallbacks(unmuteLater);
        if (audio == null) return;
        for (int k = 0; k < BEEP_STREAMS.length; k++) {
            if (!mutedByUs[k]) continue;
            mutedByUs[k] = false;
            try {
                audio.adjustStreamVolume(BEEP_STREAMS[k], AudioManager.ADJUST_UNMUTE, 0);
            } catch (Exception ignored) {
            }
        }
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
            unmuteBeeps();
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

    /** Sends the running transcript to the page; partial updates at most every 120 ms. */
    private void emit(boolean now) {
        String text = join(finals, partial);
        if (text.equals(lastEmitted)) return;
        long t = SystemClock.uptimeMillis();
        if (!now && t - lastEmit < EMIT_EVERY_MS) {
            if (!emitPending) {
                emitPending = true;
                handler.postDelayed(emitNow, EMIT_EVERY_MS - (t - lastEmit));
            }
            return;
        }
        handler.removeCallbacks(emitNow);
        emitPending = false;
        lastEmit = t;
        lastEmitted = text;
        js.run("window.nativeSpeech&&window.nativeSpeech(" + JSONObject.quote(text) + ")");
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
        if (now - lastLevel < LEVEL_EVERY_MS) return;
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
            emit(true);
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
                emit(true);
                handler.postDelayed(this::listen, 30);
                return;
            case 12: // ERROR_LANGUAGE_NOT_SUPPORTED (Android 12+)
            case 13: // ERROR_LANGUAGE_UNAVAILABLE (Android 12+)
                commitPartial();
                if (dropFastPath()) return;
                active = false;
                cancelRecognizer();
                state("error", activity.getString(R.string.arabic_unavailable));
                return;
            default:
                commitPartial();
                // The offline / on-device path failed before hearing anything: go online instead.
                if (!roundHeard && errors == 0 && dropFastPath()) return;
                retryOrFail(R.string.speech_failed);
        }
    }

    @Override
    public void onResults(Bundle results) {
        String text = best(results);
        partial = "";
        if (!text.isEmpty()) finals = join(finals, text);
        errors = 0;
        emit(true);
        if (stopping) {
            finishStop();
        } else if (active) {
            handler.postDelayed(this::listen, 30);
        }
    }

    @Override
    public void onPartialResults(Bundle partialResults) {
        String text = best(partialResults);
        if (text.isEmpty()) return;
        roundHeard = true;
        partial = text;
        emit(false);
    }

    @Override
    public void onEvent(int eventType, Bundle params) {
    }
}
