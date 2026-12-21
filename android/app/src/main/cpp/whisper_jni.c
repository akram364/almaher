// JNI bridge between QuranWhisper.java and whisper.cpp.
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "whisper.h"

static void quiet_log(enum ggml_log_level level, const char *text, void *user) {
    (void) level; (void) text; (void) user;
}

JNIEXPORT jlong JNICALL
Java_io_github_akram364_almaher_QuranWhisper_nativeInit(JNIEnv *env, jclass cls, jstring path) {
    (void) cls;
    whisper_log_set(quiet_log, NULL);
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    if (!p) return 0;
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    cp.flash_attn = false;
    struct whisper_context *ctx = whisper_init_from_file_with_params(p, cp);
    (*env)->ReleaseStringUTFChars(env, path, p);
    return (jlong) (intptr_t) ctx;
}

JNIEXPORT void JNICALL
Java_io_github_akram364_almaher_QuranWhisper_nativeFree(JNIEnv *env, jclass cls, jlong handle) {
    (void) env; (void) cls;
    if (handle) whisper_free((struct whisper_context *) (intptr_t) handle);
}

// Returns the recognised text as UTF-8 bytes (decoded in Java), or null on failure.
JNIEXPORT jbyteArray JNICALL
Java_io_github_akram364_almaher_QuranWhisper_nativeTranscribe(JNIEnv *env, jclass cls, jlong handle,
                                                               jfloatArray audio, jint threads, jint audioCtx) {
    (void) cls;
    struct whisper_context *ctx = (struct whisper_context *) (intptr_t) handle;
    if (!ctx || !audio) return NULL;
    jsize n = (*env)->GetArrayLength(env, audio);
    jfloat *samples = (*env)->GetFloatArrayElements(env, audio, NULL);
    if (!samples) return NULL;

    struct whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = threads;
    p.language = "ar";
    p.detect_language = false;
    p.translate = false;
    p.no_context = true;
    p.no_timestamps = true;
    p.single_segment = true;
    p.print_special = false;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.suppress_blank = true;
    p.temperature = 0.0f;
    p.temperature_inc = 0.0f;   // no slow retries: speed matters more here
    p.greedy.best_of = 1;
    p.audio_ctx = audioCtx;     // only encode as much as the audio needs

    int rc = whisper_full(ctx, p, samples, n);
    (*env)->ReleaseFloatArrayElements(env, audio, samples, JNI_ABORT);
    if (rc != 0) return NULL;

    size_t cap = 256, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    int segs = whisper_full_n_segments(ctx);
    for (int i = 0; i < segs; i++) {
        const char *t = whisper_full_get_segment_text(ctx, i);
        if (!t) continue;
        size_t tl = strlen(t);
        if (len + tl + 1 > cap) {
            while (len + tl + 1 > cap) cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        memcpy(buf + len, t, tl);
        len += tl;
    }
    jbyteArray out = (*env)->NewByteArray(env, (jsize) len);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, (jsize) len, (const jbyte *) buf);
    free(buf);
    return out;
}
