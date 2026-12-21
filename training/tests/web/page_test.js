// Load the real index.html in jsdom with local files, with and without models/, and drive the model hooks.
const fs = require('fs'), path = require('path');
const { JSDOM, VirtualConsole } = require('jsdom');
// node page_test.js <site root> <models dir> <page-1 audio .f32> <page-2 audio .f32>
// npm install jsdom@24 onnxruntime-web@1.20.1 ; audio: raw float32 16 kHz (scripts/make_synthetic.py helpers)
const ROOT = process.argv[2], MODELS = process.argv[3], A1 = process.argv[4], A2 = process.argv[5];
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
let CUR = null;
function file(u) {
  const p = u.replace(/^https?:\/\/[^/]+\/(almaher\/)?/, '').split('?')[0];
  if (p.startsWith('models/')) return CUR ? path.join(CUR, p.slice(7)) : null;
  return path.join(ROOT, p);
}
async function run(label) {
  const errors = [];
  const vc = new VirtualConsole(); vc.on('jsdomError', e => errors.push(String(e.message || e))); vc.on('error', e => errors.push(String(e)));
  const hook = html.replace("if(!NAT()&&!IN_CLAUDE&&window.AlmaherRecite", "window.__ev=c=>eval(c);\nif(!NAT()&&!IN_CLAUDE&&window.AlmaherRecite");
  if (hook === html) throw new Error('hook not inserted');
  const dom = new JSDOM(hook.replace('<script src="recite.js"></script>', '<script>' + fs.readFileSync(path.join(ROOT, 'recite.js'), 'utf8') + '</script>'),
    { url: 'https://example.test/almaher/', runScripts: 'dangerously', pretendToBeVisual: true, virtualConsole: vc,
      beforeParse(w) {
        w.fetch = async (u, o) => { const f = file(String(new URL(u, w.location.href))); const ok = !!f && fs.existsSync(f);
          return ok ? new Response(fs.readFileSync(f), { status: 200 }) : new Response('no', { status: 404 }) };
        w.Blob = Blob; w.TextDecoder = TextDecoder;
        w.FontFace = class { load() { return Promise.reject(new Error('no fonts in test')) } };
        Object.defineProperty(w.document, 'fonts', { value: { add() {}, ready: Promise.resolve(), load: () => Promise.resolve([]) } });
        w.requestAnimationFrame = f => setTimeout(f, 0); w.cancelAnimationFrame = clearTimeout;
        w.IntersectionObserver = class { observe() {} }; w.ResizeObserver = class { observe() {} };
        w.matchMedia = () => ({ matches: false, addEventListener() {}, addListener() {} });
        w.AudioWorkletNode = function () {}; Object.defineProperty(w.navigator, 'mediaDevices', { value: { getUserMedia: async () => ({ getTracks: () => [] }) } });
        w.HTMLMediaElement.prototype.pause = () => {}; w.HTMLMediaElement.prototype.load = () => {};
        w.scrollTo = () => {}; w.Element.prototype.scrollIntoView = () => {};
        for (const k of ['Float32Array', 'BigInt64Array', 'Int32Array', 'Uint8Array', 'Array', 'Promise']) w[k] = globalThis[k];
        const ort = require('onnxruntime-web'); const cr = ort.InferenceSession.create.bind(ort.InferenceSession);
        w.ort = { ...ort, InferenceSession: { create: (u, o) => cr(String(u).replace(/^models\//, MODELS + '/'), o) } };
      } });
  const w = dom.window;
  await new Promise(r => setTimeout(r, 2500));
  const eng = (()=>{try{return w.__ev('eng')}catch(e){return 'ERR:'+e.message}})(), badge = w.document.getElementById('engBadge').textContent;
  console.log(`[${label}] eng=${eng} badge="${badge}" errors=${errors.length}`, errors.slice(0, 3));
  return { w, errors };
}
(async () => {
  const MOD = MODELS; 
  CUR = null; const r0 = await run('no model'); if (r0.w.__ev('eng') === 'model') throw new Error('model engine without model files');
  CUR = MODELS;
  if (!MOD) return;
  const { w } = await run('with model');
  // drive the hooks: start tasmee on page 1, then feed synthetic audio of 1:7 skipping one word
  for (let k = 0; k < 50 && !w.__ev('!!(Q&&H)'); k++) await new Promise(r => setTimeout(r, 200));
  console.log('Q,H loaded:', w.__ev('!!(Q&&H)'));
  w.__ev(`page=1;nav='page';setMode('test');build();`);
  console.log('page words', w.__ev('W.length'));
  await w.__ev(`mdl.load()`);
  w.__ev(`listening=true;mdl.onWords=mdlWords;mdl.running=true;mdlTarget();mdlTick=setInterval(mdlCheck,300);
    window.__log=[];const _o=mdl.onWords;mdl.onWords=evs=>{window.__log.push('ev '+JSON.stringify(evs.map(e=>[mdlMap[e.word],e.ok,e.skipped]))+' W==mdlW '+(W===mdlW)+' listening '+listening+' eng '+eng);_o(evs)};
    const _t=mdlTarget;mdlTarget=function(){window.__log.push('retarget at '+align()+' W.len '+W.length);_t()};`);
  const buf = fs.readFileSync(A1); const a = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  const cs = w.__ev('mdl.meta.chunk_samples');
  for (let i = 0; i + cs <= a.length; i += cs) { await w.__ev('mdl').feed(a.slice(i, i + cs)); await new Promise(r => setTimeout(r, 20)); }
  console.log('align position', w.__ev('align()'), 'of', w.__ev('W.length'), 'st', w.__ev('JSON.stringify(st)'), 'forgot', w.__ev('JSON.stringify([...forgot])'));
  w.__log = [];
  for (let k = 0; k < 40 && w.__ev('page') === 1; k++) await new Promise(r => setTimeout(r, 200));
  console.log('auto advance to page', w.__ev('page'), 'W.length', w.__ev('W.length'));
  const b2 = fs.readFileSync(A2); const a2 = new Float32Array(b2.buffer, b2.byteOffset, b2.length / 4);
  for (let i = 0; i + cs <= a2.length; i += cs) { await w.__ev('mdl').feed(a2.slice(i, i + cs)); await new Promise(r => setTimeout(r, 20)); }
  console.log('page 2 align', w.__ev('align()'), 'of', w.__ev('W.length'), w.__log.filter(x => x.startsWith('retarget')));
  console.log('heard:', w.document.getElementById('heard').textContent);
  process.exit(0);
})().catch(e => { console.error('ERR', e); process.exit(1) });
