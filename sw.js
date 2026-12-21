const V='almaher-v36';
const CORE=['./','index.html','h.json','hafs.ttf','manifest.json','icon-192.png','icon-512.png','qcf.json','recite.js'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(V).then(c=>c.addAll(CORE)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==V).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{
  const r=e.request,u=new URL(r.url);
  if(r.method!=='GET'||u.hostname.includes('islamic.network')||u.hostname.includes('mp3quran.net'))return; // recitation audio and ayah timings come from the network
  if(r.mode==='navigate'||u.pathname.endsWith('index.html')){
    // page: network first so updates arrive, cache when offline
    e.respondWith(fetch(r).then(res=>{const c=res.clone();caches.open(V).then(x=>x.put('index.html',c));return res}).catch(()=>caches.match('index.html')));return}
  e.respondWith(caches.match(r).then(hit=>hit||fetch(r).then(res=>{if(res.ok&&(u.origin===location.origin||u.hostname.endsWith('gstatic.com')||u.hostname.endsWith('googleapis.com')||u.hostname==='cdn.jsdelivr.net')){const c=res.clone();caches.open(V).then(x=>x.put(r,c))}return res})))});
