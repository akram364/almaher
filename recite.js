// Almaher streaming recitation engine (onnxruntime-web).
//
//   const eng = await AlmaherRecite.probe('models/');   // null when no model files: keep the old engine
//   eng.onWords = evs => ...;     // {word, ok, skipped, gop, frame}, word = index into setTarget's list
//   await eng.load(); eng.setTarget([globalWordIndex, ...]); await eng.start();   ...   eng.stop();
//
// Every 160 ms of microphone audio is one model call (a few ms with the 10 M model),
// then the tracker moves through the expected phonemes of the target words only.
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
  const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';
  const loadScript = src => new Promise((ok, bad) => {
    if (root.ort) return ok();
    const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = bad; document.head.appendChild(s);
  });

  class AlmaherRecite {
    // base: folder with almaher_stream.int8.onnx, almaher_stream.json, phonemes.json
    // Resolves to null when the model files are not there (the app then keeps its old engine).
    static async probe(base = 'models/') {
      try {
        const r = await fetch(base + 'almaher_stream.json', { cache: 'no-cache' });
        if (!r.ok) return null;
        const meta = await r.json();
        if (!meta.chunk_samples || !meta.vocab) return null;
        const e = new AlmaherRecite(); e.base = base; e.meta = meta; return e;
      } catch (_) { return null }
    }

    // loads onnxruntime-web, the model and the phoneme table (once)
    async load() {
      if (this.sess) return;
      const [tbl] = await Promise.all([
        fetch(this.base + 'phonemes.json').then(r => { if (!r.ok) throw new Error('phonemes'); return r.json() }),
        loadScript(ORT_URL)]);
      const ort = root.ort;
      ort.env.wasm.numThreads = root.crossOriginIsolated ? 2 : 1;
      const file = this.meta.files && this.meta.files.int8 || 'almaher_stream.int8.onnx';
      this.sess = await ort.InferenceSession.create(this.base + file, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      // phonemes of every word of the mushaf, by global word index
      const vid = new Map(tbl.vocab.map((t, i) => [t, i]));
      this.wordIds = [];
      for (const key in tbl.ayat) {
        const row = tbl.ayat[key];
        row.p.split('|').forEach((wd, j) => { this.wordIds[row.w0 + j] = wd.split(' ').map(t => vid.get(t)) });
      }
      this.resetState(); this.busy = Promise.resolve();
    }

    // follow the reciter through these global word indices (in order)
    setTarget(globalWords) {
      const ids = [], wot = [];
      globalWords.forEach((g, k) => { for (const t of (this.wordIds[g] || [])) { ids.push(t); wot.push(k) } });
      this.target = globalWords;
      this.tracker = ids.length ? new StreamTracker(ids, wot) : null;
    }

    resetState() {
      const m = this.meta, L = m.n_layers, ort = root.ort;
      this.state = {
        audio_cache: new ort.Tensor('float32', new Float32Array(m.audio_cache), [1, m.audio_cache]),
        att_cache: new ort.Tensor('float32', new Float32Array(L * m.left_frames * m.d_model), [L, 1, m.left_frames, m.d_model]),
        conv_cache: new ort.Tensor('float32', new Float32Array(L * m.d_model * m.conv_cache), [L, 1, m.d_model, m.conv_cache]),
        offset: new ort.Tensor('int64', new BigInt64Array(1), [1]),
      };
    }

    // onWords(events): events[i].word is an index into the target list given to setTarget
    async start() {
      await this.load();
      this.resetState();
      this.buf = new Float32Array(this.meta.chunk_samples); this.fill = 0; this.busy = Promise.resolve(); this.running = true;
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      this.ctx = new (root.AudioContext || root.webkitAudioContext)();
      const src = this.ctx.createMediaStreamSource(this.stream);
      const code = `class P extends AudioWorkletProcessor{process(i){if(i[0]&&i[0][0])this.port.postMessage(i[0][0].slice(0));return true}}registerProcessor('almaher-tap',P)`;
      await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
      this.node = new AudioWorkletNode(this.ctx, 'almaher-tap');
      const ratio = this.ctx.sampleRate / 16000; let pos = 0;
      this.node.port.onmessage = ({ data }) => {          // linear resample to 16 kHz
        let e = 0;
        for (; pos < data.length; pos += ratio) {
          const i = Math.floor(pos), f = pos - i, x = data[i] * (1 - f) + (i + 1 < data.length ? data[i + 1] : data[i]) * f;
          this.buf[this.fill++] = x; e += x * x;
          if (this.fill === this.buf.length) { const c = this.buf; this.buf = new Float32Array(c.length); this.fill = 0; this.feed(c) }
        }
        pos -= data.length;
        this.onLevel && this.onLevel(Math.sqrt(e / Math.max(1, data.length / ratio)));
      };
      src.connect(this.node);
    }

    // one chunk of 16 kHz audio (also usable from tests / native bridges)
    feed(chunk) {
      this.busy = this.busy.then(async () => {
        if (!this.running && this.ctx) return;
        const m = this.meta, ort = root.ort, t0 = performance.now();
        const out = await this.sess.run({ chunk: new ort.Tensor('float32', chunk, [1, m.chunk_samples]), ...this.state });
        this.state = { audio_cache: out.audio_cache_out, att_cache: out.att_cache_out, conv_cache: out.conv_cache_out, offset: out.offset_out };
        this.lastMs = performance.now() - t0;
        if (!this.tracker) return;
        const evs = this.tracker.push(out.logprobs.data, m.vocab.length);
        if (evs.length && this.onWords) this.onWords(evs);
      }).catch(err => { this.onError && this.onError(err) });
      return this.busy;
    }

    stop() {
      this.running = false;
      try { this.node && this.node.disconnect(); this.stream && this.stream.getTracks().forEach(t => t.stop()); this.ctx && this.ctx.close() } catch (_) {}
      this.node = this.stream = this.ctx = null;
    }
  }

  root.AlmaherRecite = AlmaherRecite;
  root.AlmaherStreamTracker = StreamTracker;
  if (typeof module !== 'undefined') module.exports = { AlmaherRecite, StreamTracker };
})(typeof window !== 'undefined' ? window : globalThis);
