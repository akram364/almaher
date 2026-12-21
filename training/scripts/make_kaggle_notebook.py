"""Builds notebooks/almaher_train_kaggle.ipynb (run: python scripts/make_kaggle_notebook.py).

Made for "Save Version -> Save & Run All (Commit)": Kaggle runs it in the background
(up to 12 h, the browser can be closed), and everything in /kaggle/working becomes the
version's Output. A second run continues from the first run's last.pt when that
output is attached as input.
"""
import os

import nbformat as nbf

MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    MD("""# تدريب نموذج التلاوة اللحظي — الماهر (نسخة Kaggle)

**قبل التشغيل، من القائمة اليمين (Settings):**
- `Accelerator` ← **GPU T4 x2** (أو P100)
- `Internet` ← **On** (يحتاج تأكيد رقم الهاتف بحسابك مرة وحدة)

**التشغيل:** فوق يمين اضغط **Save Version** ← اختار **Save & Run All (Commit)** ← **Save**.
يشتغل بالخلفية لحد ١٢ ساعة، وتگدر تسد المتصفح والموبايل. لما يخلص، ملف النموذج يطلع بتبويب **Output**.

إذا خلص الوقت قبل ما يكمل التدريب: افتح الدفتر مرة ثانية ← **Add Input** ← **Your Work / Notebook Output**
← اختار نفس هذا الدفتر ← وسوّي **Save & Run All** مرة ثانية، يكمل من وين وقف."""),
    MD("## ١. الإعدادات"),
    CODE("""SMOKE_TEST = False          # True = تجربة سريعة بأصوات اصطناعية (دقائق) للتأكد أن كل شي يشتغل
RUN_NAME = "v1"
PRESET = "small"            # small ≈ 10M (للهاتف) ، medium ≈ 23M
EPOCHS = 30
TIME_LIMIT_HOURS = 10.0     # يوقف التدريب ويحفظ قبل ما Kaggle يقطع الجلسة (١٢ ساعة)
TRAIN_RECITERS = [
    "Husary_128kbps", "Husary_Muallim_128kbps", "Minshawy_Murattal_128kbps",
    "Abdul_Basit_Murattal_192kbps", "Abdullah_Basfar_192kbps", "Muhammad_Ayyoub_128kbps",
    "Hudhaify_128kbps", "Ghamadi_40kbps", "Saood_ash-Shuraym_128kbps",
    "Abu_Bakr_Ash-Shaatree_128kbps", "Ayman_Sowaid_64kbps",
]
TEST_RECITERS = ["Mohammad_al_Tablaway_128kbps", "Ibrahim_Akhdar_32kbps"]
SURAHS = "1-114"
REPO = "https://github.com/akram364/almaher.git"
BRANCH = "claude/project-thread-h1zz41"
"""),
    CODE("""import os, sys, glob, json, shutil, subprocess, time
T_START = time.time()
KAGGLE = os.path.exists("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.path.abspath("almaher_kaggle_out")   # saved as the version's Output
TMP = "/kaggle/tmp" if KAGGLE else os.path.abspath("almaher_kaggle_tmp")        # big files, not saved
DATA, RUN, EXPORT = f"{TMP}/data", f"{OUT}/runs/{RUN_NAME}", f"{OUT}/export/{RUN_NAME}"
for d in (OUT, TMP, DATA, RUN, EXPORT):
    os.makedirs(d, exist_ok=True)

# continue from an earlier run of this notebook, attached with Add Input
prev = sorted(glob.glob(f"/kaggle/input/**/runs/{RUN_NAME}/last.pt", recursive=True), key=os.path.getmtime)
if prev and not os.path.exists(f"{RUN}/last.pt"):
    src = os.path.dirname(prev[-1])
    for f in os.listdir(src):
        shutil.copy(os.path.join(src, f), RUN)
    print("continuing from", src, open(f"{RUN}/progress.json").read() if os.path.exists(f"{RUN}/progress.json") else "")
else:
    print("fresh start" if not prev else "already have last.pt in this run")
!nvidia-smi -L || echo "no GPU (CPU only)"
!df -h {TMP} | tail -1
"""),
    MD("## ٢. الكود والمكتبات"),
    CODE("""if os.path.exists("almaher_asr"):
    CODE_DIR = os.path.abspath(".")
else:
    CODE_DIR = f"{TMP}/almaher/training"
    if not os.path.exists(CODE_DIR):
        !git clone -q --depth 1 -b {BRANCH} {REPO} {TMP}/almaher
os.chdir(CODE_DIR)
!pip -q install -r requirements.txt
!python -m pytest -q tests
"""),
    MD("""## ٣. البيانات
تنزل من جديد كل جلسة (حوالي ساعة لكل القرّاء) لأن Kaggle ما يحفظ إلا ٢٠ GB بالـ Output.
**اقرأ شروط المواقع قبل الاستخدام** (README)."""),
    CODE("""if SMOKE_TEST:
    !python scripts/make_synthetic.py --out {DATA}/syn --ayat 1:1-7 112:1-4 113:1-5 114:1-6 --reciters 2 --takes 2
    locals_ = " ".join(f"{os.path.basename(d)}:{d}" for d in sorted(glob.glob(f"{DATA}/syn/*")))
    !python -m almaher_asr.prepare_data --out {DATA} --local {locals_} --test-reciters rec1_t1 --dev-frac 0.1
else:
    !python -m almaher_asr.prepare_data --out {DATA} --everyayah {" ".join(TRAIN_RECITERS + TEST_RECITERS)} \\
        --surahs {SURAHS} --test-reciters {" ".join(TEST_RECITERS)} --workers 16
print(open(f"{DATA}/stats.json").read())
"""),
    MD("## ٤. التدريب (يوقف ويحفظ قبل نهاية الجلسة، ويكمل بالجلسة الجاية)"),
    CODE("""left_h = TIME_LIMIT_HOURS - (time.time() - T_START) / 3600      # time already spent on downloads counts
extra = ("--preset tiny --max-steps 300 --warmup 50 --lr 3e-3 --eval-every 150 --batch-sec 60 --no-augment"
         if SMOKE_TEST else f"--preset {PRESET} --epochs {EPOCHS} --amp --workers 3 --time-limit-hours {max(0.5, left_h):.2f}")
resume = f"--resume {RUN}/last.pt" if os.path.exists(f"{RUN}/last.pt") else ""
!python -m almaher_asr.train --train {DATA}/train.jsonl --dev {DATA}/dev.jsonl --out {RUN} {extra} {resume}
prog = json.load(open(f"{RUN}/progress.json"))
print(prog)
"""),
    MD("## ٥. التصدير لـ ONNX والقياس وملف النموذج"),
    CODE("""!python -m almaher_asr.export --ckpt {RUN}/best.pt --out {EXPORT}
!python scripts/build_phoneme_table.py --out {EXPORT}/phonemes.json --tags
!python -m almaher_asr.onnx_eval --onnx {EXPORT}/almaher_stream.int8.onnx --manifest {DATA}/test.jsonl --limit 400 | tee {EXPORT}/test_results.json
!python -m almaher_asr.bench --onnx {EXPORT}/almaher_stream.int8.onnx --threads 1 2 --chunks 200
zip_path = shutil.make_archive(f"{OUT}/almaher_model_{RUN_NAME}", "zip", EXPORT)
print(zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB")
if prog["finished"]:
    print("✓ التدريب خلص. نزّل almaher_model_%s.zip من تبويب Output ودزّه." % RUN_NAME)
else:
    print("التدريب ما خلص بعد (%d من %d خطوة). الملف الحالي يشتغل بس أضعف. "
          "ضيف Output هذا الدفتر كـ Input وسوّي Save & Run All مرة ثانية حتى يكمل." % (prog["step"], prog["total"]))
"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True}})
out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "almaher_train_kaggle.ipynb")
nbf.write(nb, out)
print(os.path.abspath(out))
