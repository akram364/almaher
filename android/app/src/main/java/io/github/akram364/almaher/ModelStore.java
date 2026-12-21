package io.github.akram364.almaher;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;

/**
 * Downloads the Quran recitation model once, from this project's own GitHub release, and checks
 * its SHA-256 before it is used, so a damaged or altered file is never loaded.
 */
final class ModelStore {

    static final String NAME = "quran-base-q5_1.bin";
    static final String URL_STRING = "https://github.com/akram364/almaher/releases/download/quran-model-v1/" + NAME;
    static final String SHA256 = "acc1f03c8b1468b674b4fab50e0b2312cff982ba0001cd16fe36ca23862b6536";
    static final long SIZE = 59707625L;

    interface Callback {
        void onProgress(long done, long total);
        void onDone();
        void onError(String message);
    }

    private final Context context;
    private final Handler main = new Handler(Looper.getMainLooper());
    private volatile boolean cancelled;
    private Thread thread;

    ModelStore(Context context) {
        this.context = context.getApplicationContext();
    }

    File file() {
        return new File(new File(context.getFilesDir(), "models"), NAME);
    }

    boolean ready() {
        File f = file();
        return f.isFile() && f.length() == SIZE;
    }

    static int sizeMb() {
        return Math.round(SIZE / (1024f * 1024f));
    }

    boolean downloading() {
        return thread != null && thread.isAlive();
    }

    void cancel() {
        cancelled = true;
    }

    void download(Callback cb) {
        if (downloading()) return;
        cancelled = false;
        thread = new Thread(() -> run(cb), "quran-model-download");
        thread.start();
    }

    private void run(Callback cb) {
        File target = file();
        File dir = target.getParentFile();
        if (dir != null) dir.mkdirs();
        File part = new File(dir, NAME + ".part");
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(URL_STRING).openConnection();
            conn.setInstanceFollowRedirects(true);
            conn.setConnectTimeout(20000);
            conn.setReadTimeout(30000);
            if (conn.getResponseCode() != 200) throw new Exception("HTTP " + conn.getResponseCode());
            long total = conn.getContentLengthLong() > 0 ? conn.getContentLengthLong() : SIZE;
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            long done = 0, lastPost = 0;
            try (InputStream in = conn.getInputStream(); FileOutputStream out = new FileOutputStream(part)) {
                byte[] buf = new byte[64 * 1024];
                int n;
                while ((n = in.read(buf)) > 0) {
                    if (cancelled) throw new InterruptedException();
                    out.write(buf, 0, n);
                    sha.update(buf, 0, n);
                    done += n;
                    if (done - lastPost > 512 * 1024) {
                        lastPost = done;
                        final long d = done, t = total;
                        main.post(() -> cb.onProgress(d, t));
                    }
                }
            }
            StringBuilder hex = new StringBuilder();
            for (byte b : sha.digest()) hex.append(String.format("%02x", b));
            if (!SHA256.equals(hex.toString())) throw new SecurityException("checksum");
            if (target.exists()) target.delete();
            if (!part.renameTo(target)) throw new Exception("rename");
            main.post(cb::onDone);
        } catch (InterruptedException e) {
            part.delete();
        } catch (SecurityException e) {
            part.delete();
            main.post(() -> cb.onError("الملف اللي نزل ما يطابق النموذج الأصلي، حاول مرة ثانية"));
        } catch (Exception e) {
            part.delete();
            main.post(() -> cb.onError("ما كمل التنزيل. تأكد من الإنترنت وحاول مرة ثانية"));
        } finally {
            if (conn != null) conn.disconnect();
        }
    }
}
