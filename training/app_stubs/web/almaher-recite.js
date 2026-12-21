// Almaher streaming recitation engine for the web app (stub, not wired into the app yet).
//
//   <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
//   <script src="almaher-recite.js"></script>
//   const eng = await AlmaherRecite.create({ modelUrl: 'models/almaher_stream.int8.onnx',
//                                            metaUrl: 'models/almaher_stream.json',
//                                            phonemesUrl: 'models/phonemes.json' });
//   eng.onWord = ev => reveal(ev.globalWord, ev.ok);          // fires within a fraction of a second
//   await eng.start({ surah: 1, ayah: 1, ayatAhead: 3 });     // follows the reciter from 1:1
//   ...  eng.stop();
//
// Every 160 ms of microphone audio is one model call (a few ms with the 10 M model),
// then the tracker moves through the expected phonemes of the next ayat only.
(function (root) {
  'use strict';
  const NEG = -1e9;

  // ------------------------------------------------------------ tracker (port of tracker.py)
  class StreamTracker {
    constructor(tokenIds, wordOfToken, opt = {}) {
      const S = 2 * tokenIds.length + 1;
      this.S = S;
      this.ext = new Int32Array(S);
      for (let k = 0; k < tokenIds.length; k++) this.ext[2 * k + 1] = tokenIds[k];
      this.wordOfState = new Int32Array(S).fill(-1);
      for (let k = 0; k < tokenIds.length; k++) this.wordOfState[2 * k + 1] = wordOfToken[k];
      for (let s = 2; s < S; s += 2) this.wordOfState[s] = this.wordOfState[s - 1];
      this.nWords = tokenIds.length ? Math.max(...wordOfToken) + 1 : 0;
      this.lastState = new Int32Array(this.nWords);
      this.firstBlank = new Int32Array(this.nWords);
      for (let k = 0; k < wordOfToken.length; k++) this.lastState[wordOfToken[k]] = 2 * k + 1;
      for (let k = wordOfToken.length - 1; k >= 0; k--) this.firstBlank[wordOfToken[k]] = 2 * k;
      this.skipOk = new Uint8Array(S);
      for (let s = 3; s < S; s += 2) this.skipOk[s] = 1;   // geminate as one spike is allowed (see tracker.py)
      this.garbage = opt.garbage ?? -3.5;
      this.skipPenalty = opt.skipPenalty ?? -8.0;
      this.okThreshold = opt.okThreshold ?? -2.5;
      this.delta = new Float32Array(S).fill(NEG); this.delta[0] = 0;
      this.next = new Float32Array(S);
      this.t = 0; this.nextWord = 0;
      this.W = 256;                                   // history of the best paths (~10 s)
      this.back = new Int32Array(this.W * S);
      this.good = new Float32Array(this.W * S);
      this.src = new Int32Array(S);
    }
    _judge(sEnd, uptoWord) {
      const S = this.S, first = this.firstBlank[this.nextWord];
      const seen = new Int32Array(this.nWords), gsum = new Float32Array(this.nWords);
      let st = sEnd, tt = this.t - 1;
      while (tt >= 0 && tt > this.t - 1 - this.W && st >= first) {
        const w = this.wordOfState[st], slot = (tt % this.W) * S;
        if ((st & 1) === 1 && w >= 0) { seen[w]++; gsum[w] += this.good[slot + st]; }
        st = this.back[slot + st]; tt--;
      }
      const ev = [];
      for (let k = this.nextWord; k <= uptoWord; k++) {
        const skipped = seen[k] === 0, g = seen[k] ? gsum[k] / seen[k] : -Infinity;
        ev.push({ word: k, frame: this.t - 1, gop: g, ok: !skipped && g >= this.okThreshold, skipped });
      }
      this.nextWord = uptoWord + 1;
      return ev;
    }
    // frames: Float32Array [C*V] log-probs, V = vocab size
    push(frames, V) {
      const ev = [], d = this.delta, nw = this.next, S = this.S, src = this.src;
      for (let off = 0; off < frames.length; off += V) {
        let bestFree = NEG;
        for (let v = 0; v < V; v++) if (frames[off + v] > bestFree) bestFree = frames[off + v];
        for (let s = 0; s < S; s++) {
          let p = d[s], from = s;
          if (s > 0 && d[s - 1] > p) { p = d[s - 1]; from = s - 1; }
          if (s > 1 && this.skipOk[s] && d[s - 2] > p) { p = d[s - 2]; from = s - 2; }
          nw[s] = p; src[s] = from;
        }
        const w0 = Math.max(0, this.nextWord - 1), w1 = Math.min(this.nWords - 1, this.nextWord + 2);
        for (let w = w0; w < w1; w++) {
          const a = this.firstBlank[w], b = this.firstBlank[w + 1];
          const fa = (a > 0 && d[a - 1] > d[a]) ? a - 1 : a, v = d[fa] + this.skipPenalty;
          if (v > nw[b]) { nw[b] = v; src[b] = fa; }
          if (v > nw[b + 1]) { nw[b + 1] = v; src[b + 1] = fa; }
        }
        const slot = (this.t % this.W) * S;
        let mx = NEG, arg = 0;
        for (let s = 0; s < S; s++) {
          const x = frames[off + this.ext[s]];
          const e = (s & 1) === 0 ? Math.max(x, bestFree + this.garbage) : x;
          nw[s] += e;
          if (nw[s] > mx) { mx = nw[s]; arg = s; }
          this.back[slot + s] = src[s];
          this.good[slot + s] = x - bestFree;
        }
        for (let s = 0; s < S; s++) d[s] = nw[s] - mx;
        this.t++;
        let k = this.nextWord;
        while (k < this.nWords && arg > this.lastState[k]) k++;
        if (k > this.nextWord) ev.push(...this._judge(arg, k - 1));
      }
      return ev;
    }
  }

  // ------------------------------------------------------------ engine
  class AlmaherRecite {
    static async create({ modelUrl, metaUrl, phonemesUrl, threads = 2 }) {
      const e = new AlmaherRecite();
      e.meta = await (await fetch(metaUrl)).json();
      e.table = await (await fetch(phonemesUrl)).json();   // built by scripts/build_phoneme_table.py
      ort.env.wasm.numThreads = threads;                    // needs cross-origin isolation for >1
      e.sess = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
      e.onWord = () => {}; e.onLevel = () => {};
      return e;
    }

    // expected phonemes of `count` ayat from (surah, ayah)
    expected(surah, ayah, count) {
      const ids = [], wot = [], glob = [];
      let w = 0;
      for (let k = 0; k < count; k++) {
        const key = `${surah}:${ayah + k}`, row = this.table.ayat[key];
        if (!row) break;
        const words = row.p.split('|');
        words.forEach((wd, j) => {
          wd.split(' ').forEach(t => { ids.push(this.table.vocab.indexOf(t)); wot.push(w); });
          glob.push(row.w0 + j); w++;
        });
      }
      return { ids, wot, glob };
    }

    resetState() {
      const m = this.meta, L = m.n_layers;
      this.state = {
        audio_cache: new ort.Tensor('float32', new Float32Array(m.audio_cache), [1, m.audio_cache]),
        att_cache: new ort.Tensor('float32', new Float32Array(L * m.left_frames * m.d_model), [L, 1, m.left_frames, m.d_model]),
        conv_cache: new ort.Tensor('float32', new Float32Array(L * m.d_model * m.conv_cache), [L, 1, m.d_model, m.conv_cache]),
        offset: new ort.Tensor('int64', new BigInt64Array(1), [1]),
      };
    }

    async start({ surah, ayah, ayatAhead = 3 }) {
      this.target = this.expected(surah, ayah, ayatAhead);
      this.tracker = new StreamTracker(this.target.ids, this.target.wot);
      this.resetState();
      this.buf = new Float32Array(this.meta.chunk_samples); this.fill = 0; this.busy = Promise.resolve();
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      this.ctx = new AudioContext();
      const src = this.ctx.createMediaStreamSource(this.stream);
      const code = `class P extends AudioWorkletProcessor{process(i){if(i[0][0])this.port.postMessage(i[0][0].slice(0));return true}}registerProcessor('almaher-tap',P)`;
      await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
      this.node = new AudioWorkletNode(this.ctx, 'almaher-tap');
      const ratio = this.ctx.sampleRate / 16000; let pos = 0;
      this.node.port.onmessage = ({ data }) => {          // linear resample to 16 kHz
        for (; pos < data.length; pos += ratio) {
          const i = Math.floor(pos), f = pos - i, x = data[i] * (1 - f) + (data[i + 1] ?? data[i]) * f;
          this.buf[this.fill++] = x;
          if (this.fill === this.buf.length) { const c = this.buf; this.buf = new Float32Array(c.length); this.fill = 0; this.feed(c); }
        }
        pos -= data.length;
      };
      src.connect(this.node);
    }

    feed(chunk) {   // runs chunks strictly in order
      this.busy = this.busy.then(async () => {
        const m = this.meta;
        const out = await this.sess.run({ chunk: new ort.Tensor('float32', chunk, [1, m.chunk_samples]), ...this.state });
        this.state = { audio_cache: out.audio_cache_out, att_cache: out.att_cache_out, conv_cache: out.conv_cache_out, offset: out.offset_out };
        const evs = this.tracker.push(out.logprobs.data, m.vocab.length);
        for (const e of evs) this.onWord({ ...e, globalWord: this.target.glob[e.word] });
      });
    }

    stop() {
      try { this.node && this.node.disconnect(); this.stream && this.stream.getTracks().forEach(t => t.stop()); this.ctx && this.ctx.close(); } catch (_) {}
    }
  }

  root.AlmaherRecite = AlmaherRecite;
  root.AlmaherStreamTracker = StreamTracker;
  if (typeof module !== 'undefined') module.exports = { AlmaherRecite, StreamTracker };
})(typeof window !== 'undefined' ? window : globalThis);
