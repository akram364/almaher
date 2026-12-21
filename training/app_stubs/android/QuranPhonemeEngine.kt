// Almaher streaming recitation engine for Android (stub, not wired into the app yet).
//
// build.gradle:  implementation "com.microsoft.onnxruntime:onnxruntime-android:1.20.0"
// assets/: almaher_stream.int8.onnx, almaher_stream.json, phonemes.json (from export/)
//
//   val eng = QuranPhonemeEngine(context)
//   eng.onWord = { ev -> runOnUiThread { reveal(ev.globalWord, ev.ok) } }
//   eng.start(surah = 1, ayah = 1, ayatAhead = 3)      // needs RECORD_AUDIO permission
//   ...  eng.stop()
//
// Each 160 ms chunk of mic audio = one ONNX call (a few ms on a mid-range phone for the
// 10 M model, measure with the benchmark) + the tracker over the next expected phonemes.
package app.almaher.recite

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import org.json.JSONObject
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.concurrent.thread
import kotlin.math.max

data class WordEvent(val word: Int, val globalWord: Int, val frame: Int, val gop: Float, val ok: Boolean, val skipped: Boolean)

/** Port of tracker.py: CTC Viterbi over the expected phonemes only, judged on the winning path. */
class StreamTracker(tokenIds: IntArray, wordOfToken: IntArray,
                    private val garbage: Float = -3.5f, private val skipPenalty: Float = -8f,
                    private val okThreshold: Float = -2.5f) {
    data class Event(val word: Int, val frame: Int, val gop: Float, val ok: Boolean, val skipped: Boolean)

    private val S = 2 * tokenIds.size + 1
    private val ext = IntArray(S).also { for (k in tokenIds.indices) it[2 * k + 1] = tokenIds[k] }
    private val wordOfState = IntArray(S) { -1 }
    val nWords = (wordOfToken.maxOrNull() ?: -1) + 1
    private val lastState = IntArray(nWords)
    private val firstBlank = IntArray(nWords)
    private val skipOk = BooleanArray(S)
    private val delta = FloatArray(S) { NEG }.also { it[0] = 0f }
    private val next = FloatArray(S)
    private val src = IntArray(S)
    private val W = 256                                  // history of the best paths (~10 s)
    private val back = IntArray(W * S)
    private val good = FloatArray(W * S)
    private var t = 0
    private var nextWord = 0

    init {
        for (k in tokenIds.indices) wordOfState[2 * k + 1] = wordOfToken[k]
        for (s in 2 until S step 2) wordOfState[s] = wordOfState[s - 1]
        for (k in wordOfToken.indices) lastState[wordOfToken[k]] = 2 * k + 1
        for (k in wordOfToken.indices.reversed()) firstBlank[wordOfToken[k]] = 2 * k
        for (s in 3 until S step 2) skipOk[s] = true   // geminate as one spike is allowed (see tracker.py)
    }

    private fun judge(sEnd: Int, uptoWord: Int): List<Event> {
        val first = firstBlank[nextWord]
        val seen = IntArray(nWords); val gsum = FloatArray(nWords)
        var st = sEnd; var tt = t - 1
        while (tt >= 0 && tt > t - 1 - W && st >= first) {
            val w = wordOfState[st]; val slot = (tt % W) * S
            if (st and 1 == 1 && w >= 0) { seen[w]++; gsum[w] += good[slot + st] }
            st = back[slot + st]; tt--
        }
        val ev = ArrayList<Event>()
        for (k in nextWord..uptoWord) {
            val skipped = seen[k] == 0
            val g = if (seen[k] > 0) gsum[k] / seen[k] else Float.NEGATIVE_INFINITY
            ev.add(Event(k, t - 1, g, !skipped && g >= okThreshold, skipped))
        }
        nextWord = uptoWord + 1
        return ev
    }

    /** frames: [C*V] log-probs of the new frames */
    fun push(frames: FloatArray, V: Int): List<Event> {
        val ev = ArrayList<Event>()
        var off = 0
        while (off < frames.size) {
            var bestFree = NEG
            for (v in 0 until V) bestFree = max(bestFree, frames[off + v])
            for (s in 0 until S) {
                var p = delta[s]; var from = s
                if (s > 0 && delta[s - 1] > p) { p = delta[s - 1]; from = s - 1 }
                if (s > 1 && skipOk[s] && delta[s - 2] > p) { p = delta[s - 2]; from = s - 2 }
                next[s] = p; src[s] = from
            }
            for (w in max(0, nextWord - 1) until minOf(nWords - 1, nextWord + 2)) {
                val a = firstBlank[w]; val b = firstBlank[w + 1]
                val fa = if (a > 0 && delta[a - 1] > delta[a]) a - 1 else a
                val v = delta[fa] + skipPenalty
                if (v > next[b]) { next[b] = v; src[b] = fa }
                if (v > next[b + 1]) { next[b + 1] = v; src[b + 1] = fa }
            }
            val slot = (t % W) * S
            var mx = NEG; var arg = 0
            for (s in 0 until S) {
                val x = frames[off + ext[s]]
                val e = if (s and 1 == 0) max(x, bestFree + garbage) else x
                next[s] += e
                if (next[s] > mx) { mx = next[s]; arg = s }
                back[slot + s] = src[s]; good[slot + s] = x - bestFree
            }
            for (s in 0 until S) delta[s] = next[s] - mx
            t++
            var k = nextWord
            while (k < nWords && arg > lastState[k]) k++
            if (k > nextWord) ev.addAll(judge(arg, k - 1))
            off += V
        }
        return ev
    }

    companion object { const val NEG = -1e9f }
}

class QuranPhonemeEngine(private val ctx: Context, threads: Int = 2) {
    private val env = OrtEnvironment.getEnvironment()
    private val meta = JSONObject(ctx.assets.open("almaher_stream.json").bufferedReader().readText())
    private val table = JSONObject(ctx.assets.open("phonemes.json").bufferedReader().readText())
    private val vocab = table.getJSONArray("vocab").let { a -> List(a.length()) { a.getString(it) } }
    private val session: OrtSession = env.createSession(ctx.assets.open("almaher_stream.int8.onnx").readBytes(),
        OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads); setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) })
    private val chunkSamples = meta.getInt("chunk_samples")
    private val L = meta.getInt("n_layers"); private val left = meta.getInt("left_frames")
    private val D = meta.getInt("d_model"); private val K1 = meta.getInt("conv_cache")
    private val ac = meta.getInt("audio_cache")
    @Volatile private var running = false
    var onWord: (WordEvent) -> Unit = {}

    @SuppressLint("MissingPermission")
    fun start(surah: Int, ayah: Int, ayatAhead: Int = 3) {
        val ids = ArrayList<Int>(); val wot = ArrayList<Int>(); val glob = ArrayList<Int>()
        var w = 0
        for (k in 0 until ayatAhead) {
            val row = table.getJSONObject("ayat").optJSONObject("$surah:${ayah + k}") ?: break
            row.getString("p").split("|").forEachIndexed { j, wd ->
                wd.split(" ").forEach { ids.add(vocab.indexOf(it)); wot.add(w) }
                glob.add(row.getInt("w0") + j); w++
            }
        }
        val tracker = StreamTracker(ids.toIntArray(), wot.toIntArray())
        running = true
        thread(name = "almaher-recite", priority = Thread.MAX_PRIORITY) {
            val minBuf = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
            val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT, max(minBuf, chunkSamples * 4 * 2))
            var audioCache = FloatArray(ac); var att = FloatArray(L * left * D); var conv = FloatArray(L * D * K1)
            var offset = 0L
            val chunk = FloatArray(chunkSamples)
            rec.startRecording()
            try {
                while (running) {
                    var got = 0
                    while (got < chunkSamples && running) got += rec.read(chunk, got, chunkSamples - got, AudioRecord.READ_BLOCKING)
                    if (!running) break
                    val inputs = mapOf(
                        "chunk" to OnnxTensor.createTensor(env, FloatBuffer.wrap(chunk), longArrayOf(1, chunkSamples.toLong())),
                        "audio_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(audioCache), longArrayOf(1, ac.toLong())),
                        "att_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(att), longArrayOf(L.toLong(), 1, left.toLong(), D.toLong())),
                        "conv_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(conv), longArrayOf(L.toLong(), 1, D.toLong(), K1.toLong())),
                        "offset" to OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(offset)), longArrayOf(1)))
                    session.run(inputs).use { out ->
                        val lp = (out.get("logprobs").get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
                        audioCache = (out.get("audio_cache_out").get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
                        att = (out.get("att_cache_out").get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
                        conv = (out.get("conv_cache_out").get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
                        offset = (out.get("offset_out").get() as OnnxTensor).longBuffer.get(0)
                        for (e in tracker.push(lp, vocab.size))
                            onWord(WordEvent(e.word, glob[e.word], e.frame, e.gop, e.ok, e.skipped))
                    }
                    inputs.values.forEach { it.close() }
                }
            } finally { rec.stop(); rec.release() }
        }
    }

    fun stop() { running = false }
}
