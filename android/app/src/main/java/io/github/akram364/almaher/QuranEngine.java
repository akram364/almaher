package io.github.akram364.almaher;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * Voice tasmee with the on-device Quran recitation model. Records the microphone, finds where the
 * reciter speaks and pauses, and transcribes the current stretch of recitation about every
 * 0.7 seconds, so words appear while reciting. A stretch is closed at a pause (or after 12 s)
 * and its text is kept. Nothing leaves the phone.
 */
final class QuranEngine {

    interface Listener {
        void onState(String state, String message);
        void onText(String text);
        void onLevel(float rms, float lag);
    }

    private static final int RATE = 16000;
    private static final int CHUNK = RATE / 10;               // 100 ms
    private static final int PREROLL = RATE * 3 / 10;         // keep 0.3 s before speech starts
    private static final int MAX_STRETCH = RATE * 12;         // close a stretch after 12 s
    private static final int DECODE_EVERY = RATE * 7 / 10;    // new audio needed for a live update
    private static final int CLOSE_AFTER_SILENCE_MS = 700;

    private final Listener listener;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final int threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));

    private long ctx;
    private Thread worker;
    private volatile boolean running;
    private volatile boolean finishing;

    QuranEngine(Listener listener) {
        this.listener = listener;
    }

    boolean isRunning() {
        return worker != null && worker.isAlive();
    }

    void start(File model) {
        if (isRunning()) return;
        running = true;
        finishing = false;
        worker = new Thread(() -> run(model), "quran-tasmee");
        worker.setPriority(Thread.MAX_PRIORITY);
        worker.start();
    }

    /** Stop listening, transcribe what was said last, then report idle. */
    void stop() {
        if (!isRunning()) return;
        finishing = true;
        running = false;
        post(() -> listener.onState("finishing", null));
    }

    /** Stop at once without a last transcription (app going to the background). */
    void cancel() {
        finishing = false;
        running = false;
    }

    /** Frees the model; call when the app closes. */
    void release() {
        cancel();
        Thread t = worker;
        if (t != null) {
            try {
                t.join(3000);
            } catch (InterruptedException ignored) {
            }
        }
        if (ctx != 0) {
            QuranWhisper.nativeFree(ctx);
            ctx = 0;
        }
    }

    private void post(Runnable r) {
        main.post(r);
    }

    @SuppressLint("MissingPermission") // checked by Tasmee before starting
    private void run(File model) {
        if (ctx == 0) {
            post(() -> listener.onState("loading", null));
            if (!QuranWhisper.load()) {
                fail("ما كدرنا نشغّل نموذج التلاوة على هذا الجهاز");
                return;
            }
            ctx = QuranWhisper.nativeInit(model.getAbsolutePath());
            if (ctx == 0) {
                fail("ملف نموذج التلاوة تالف، احذفه وأعد تنزيله");
                return;
            }
        }
        if (!running) {
            post(() -> listener.onState("idle", null));
            return;
        }

        int minBuf = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT);
        int bufBytes = Math.max(minBuf, RATE * 4 * 8); // room for 8 s while a transcription runs
        AudioRecord rec;
        try {
            rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT, bufBytes);
            if (rec.getState() != AudioRecord.STATE_INITIALIZED) throw new IllegalStateException();
            rec.startRecording();
        } catch (Exception e) {
            fail("ما كدرنا نشغّل المايك");
            return;
        }
        post(() -> listener.onState("listening", null));

        float[] chunk = new float[CHUNK];
        float[] stretch = new float[MAX_STRETCH + CHUNK];
        int len = 0;              // samples in the current stretch
        int decodedAt = 0;        // stretch length at the last live update
        boolean speaking = false;
        int silenceMs = 0, speechMs = 0;
        float noise = 0.004f;
        String finals = "";
        String live = "";
        long lastLevel = 0;

        while (running) {
            int got = rec.read(chunk, 0, CHUNK, AudioRecord.READ_BLOCKING);
            if (got <= 0) continue;

            double sum = 0;
            for (int k = 0; k < got; k++) sum += chunk[k] * chunk[k];
            float rms = (float) Math.sqrt(sum / got);
            boolean voiced = rms > Math.max(0.012f, noise * 3f);
            if (!voiced) noise = noise * 0.95f + rms * 0.05f;

            System.arraycopy(chunk, 0, stretch, len, got);
            len += got;

            if (voiced) {
                speaking = true;
                silenceMs = 0;
                speechMs += 100;
            } else if (speaking) {
                silenceMs += 100;
            } else if (len > PREROLL) {
                // Not reciting yet: keep only a short lead-in.
                System.arraycopy(stretch, len - PREROLL, stretch, 0, PREROLL);
                len = PREROLL;
            }

            long now = SystemClock.uptimeMillis();
            if (now - lastLevel > 150) {
                lastLevel = now;
                float lag = speaking ? (len - decodedAt) / (float) RATE : 0f;
                final float r = rms, l = lag;
                post(() -> listener.onLevel(r, l));
            }

            if (!speaking) continue;
            boolean close = (silenceMs >= CLOSE_AFTER_SILENCE_MS && speechMs >= 300) || len >= MAX_STRETCH;
            if (close) {
                String text = transcribe(stretch, len);
                finals = join(finals, text);
                live = "";
                final String all = finals;
                post(() -> listener.onText(all));
                len = 0;
                decodedAt = 0;
                speaking = false;
                speechMs = 0;
                silenceMs = 0;
            } else if (len - decodedAt >= DECODE_EVERY && speechMs >= 300) {
                live = transcribe(stretch, len);
                decodedAt = len;
                final String all = join(finals, live);
                post(() -> listener.onText(all));
            }
        }

        try {
            rec.stop();
        } catch (Exception ignored) {
        }
        rec.release();

        if (finishing && speaking && speechMs >= 200) {
            String text = transcribe(stretch, len);
            final String all = join(finals, text);
            post(() -> listener.onText(all));
        }
        post(() -> listener.onState("idle", null));
    }

    private String transcribe(float[] stretch, int len) {
        // whisper needs at least a second of audio: pad short stretches with silence.
        int n = Math.max(len, RATE * 11 / 10);
        float[] audio = Arrays.copyOf(stretch, n);
        if (n > len) Arrays.fill(audio, len, n, 0f);
        int audioCtx = Math.min(1500, (int) (n / (float) RATE * 50f) + 64);
        byte[] out = QuranWhisper.nativeTranscribe(ctx, audio, threads, audioCtx);
        if (out == null) return "";
        return clean(new String(out, StandardCharsets.UTF_8));
    }

    /** Drops notes the model sometimes adds, like [موسيقى] or (تصفيق). */
    private static String clean(String t) {
        t = t.replaceAll("\\[[^\\]]*\\]", " ").replaceAll("\\([^)]*\\)", " ").replace('\uFFFD', ' ');
        return t.replaceAll("\\s+", " ").trim();
    }

    private static String join(String a, String b) {
        a = a == null ? "" : a.trim();
        b = b == null ? "" : b.trim();
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;
        return a + " " + b;
    }

    private void fail(String msg) {
        running = false;
        post(() -> listener.onState("error", msg));
    }
}
