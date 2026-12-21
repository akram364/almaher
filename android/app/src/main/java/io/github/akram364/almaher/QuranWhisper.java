package io.github.akram364.almaher;

import android.os.Build;
import android.os.Process;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.Arrays;

/** The on-device recitation model (whisper.cpp). Loaded only on phones that can run it well. */
final class QuranWhisper {
    private QuranWhisper() {}

    private static Boolean loaded;
    private static Boolean supported;

    /** A 64-bit ARM phone with the dot-product and fp16 instructions (most phones from 2018 on). */
    static synchronized boolean deviceSupported() {
        if (supported != null) return supported;
        boolean ok = Process.is64Bit() && Arrays.asList(Build.SUPPORTED_64_BIT_ABIS).contains("arm64-v8a");
        if (ok) {
            StringBuilder sb = new StringBuilder();
            try (BufferedReader r = new BufferedReader(new FileReader("/proc/cpuinfo"))) {
                String line;
                while ((line = r.readLine()) != null) {
                    if (line.startsWith("Features")) sb.append(line).append(' ');
                }
            } catch (Exception e) {
                ok = false;
            }
            String f = " " + sb + " ";
            ok = ok && f.contains(" asimddp ") && (f.contains(" fphp ") || f.contains(" asimdhp "));
        }
        supported = ok;
        return ok;
    }

    static synchronized boolean load() {
        if (loaded == null) {
            try {
                System.loadLibrary("almaher_whisper");
                loaded = true;
            } catch (Throwable t) {
                loaded = false;
            }
        }
        return loaded;
    }

    static native long nativeInit(String modelPath);

    static native void nativeFree(long handle);

    static native byte[] nativeTranscribe(long handle, float[] audio, int threads, int audioCtx);
}
