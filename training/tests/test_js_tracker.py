"""The web tracker (app_stubs/web/almaher-recite.js) must give the same words as tracker.py."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_tracker_align import Q, fake_logp, phonemize, TOK2ID, VOCAB  # noqa: E402

JS = os.path.join(os.path.dirname(__file__), "..", "..", "recite.js")   # the web app engine


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("case", ["ok", "skip"])
def test_js_matches_python(tmp_path, case):
    ph = phonemize(Q.words(2, 255))
    said = ph if case == "ok" else [p for p in ph if p.word != 4]
    lp = fake_logp(said, rng=np.random.default_rng(3)).astype(np.float32)
    from almaher_asr.tracker import StreamTracker
    tr = StreamTracker([TOK2ID[p.tok] for p in ph], [p.word for p in ph])
    py = []
    for i in range(0, len(lp), 4):
        py += [(e.word, e.frame, bool(e.ok), bool(e.skipped)) for e in tr.push(lp[i:i + 4])]
    data = {"ids": [TOK2ID[p.tok] for p in ph], "wot": [p.word for p in ph], "lp": lp.ravel().tolist(),
            "V": len(VOCAB), "chunk": 4}
    f = tmp_path / "in.json"
    f.write_text(json.dumps(data))
    code = f"""
const {{ StreamTracker }} = require({json.dumps(os.path.abspath(JS))});
const d = JSON.parse(require('fs').readFileSync({json.dumps(str(f))}, 'utf8'));
const tr = new StreamTracker(d.ids, d.wot); const lp = Float32Array.from(d.lp); const out = [];
const step = d.V * d.chunk;
for (let i = 0; i < lp.length; i += step) for (const e of tr.push(lp.subarray(i, i + step), d.V)) out.push([e.word, e.frame, e.ok, e.skipped]);
console.log(JSON.stringify(out));"""
    js = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert [tuple(x) for x in js] == py
    if case == "skip":
        assert any(w == 4 and sk for w, _, _, sk in py)
