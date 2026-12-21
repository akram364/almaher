"""Builds notebooks/almaher_train_colab.ipynb (run: python scripts/make_notebook.py)."""
import os

import nbformat as nbf

MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    MD("""# تدريب نموذج التلاوة اللحظي — الماهر

نموذج صغير (حوالي ١٠ مليون معامل، ١٠ ميغا بعد الضغط) يسمع التلاوة كل **١٦٠ ملي ثانية** ويطابقها حرف بحرف ويه نص الآية،
ويطلع منه ملف ONNX يشتغل بالهاتف أو المتصفح.

**قبل لا تبدي:** من القائمة فوق اختار `Runtime ← Change runtime type ← T4 GPU`، وبعدين شغّل الخلايا وحدة وحدة من فوق لجوّه.

التدريب ينحفظ على Google Drive كل شوية، فإذا انقطع Colab ترجع تشغّل نفس الخلايا ويكمل من وين وقف."""),
    MD("## ١. الإعدادات"),
    CODE("""# ---- غيّر هنا إذا تريد ----
SMOKE_TEST = False          # True = تجربة سريعة بأصوات اصطناعية (بدون تنزيل)، للتأكد أن كل شي يشتغل
USE_DRIVE = True            # حفظ النماذج والتقدم على Google Drive
RUN_NAME = "v1"
PRESET = "small"            # small ≈ 10M (للهاتف) ، medium ≈ 23M (أدق وأثقل)
EPOCHS = 30
# مجلدات everyayah.com (رواية حفص). الأسماء الغلط تنتخطّى تلقائياً.
TRAIN_RECITERS = [
    "Husary_128kbps", "Husary_Muallim_128kbps", "Minshawy_Murattal_128kbps",
    "Abdul_Basit_Murattal_192kbps", "Abdullah_Basfar_192kbps", "Muhammad_Ayyoub_128kbps",
    "Hudhaify_128kbps", "Ghamadi_40kbps", "Saood_ash-Shuraym_128kbps",
    "Abu_Bakr_Ash-Shaatree_128kbps", "Ayman_Sowaid_64kbps",
]
TEST_RECITERS = ["Mohammad_al_Tablaway_128kbps", "Ibrahim_Akhdar_32kbps"]   # ما يدخلن بالتدريب، للقياس فقط
SURAHS = "1-114"
NOISE_DIR = None            # مجلد أصوات ضوضاء 16kHz (اختياري) يقوّي النموذج على أصوات البيت والسيارة
REPO = "https://github.com/akram364/almaher.git"
BRANCH = "claude/project-thread-h1zz41"
"""),
    CODE("""import os, subprocess, sys, json, glob
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and USE_DRIVE and not SMOKE_TEST:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/almaher_model"
else:
    WORK = os.path.abspath("almaher_work")
DATA = "/content/data" if IN_COLAB else os.path.join(WORK, "data")
RUN = os.path.join(WORK, "runs", RUN_NAME)
EXPORT = os.path.join(WORK, "export", RUN_NAME)
for d in (WORK, DATA, RUN, EXPORT):
    os.makedirs(d, exist_ok=True)
print("WORK =", WORK)
!nvidia-smi -L || echo "no GPU (CPU only)"
"""),
    MD("## ٢. تنزيل الكود والمكتبات"),
    CODE("""if os.path.exists("almaher_asr"):          # running inside the repo's training/ folder already
    CODE_DIR = os.path.abspath(".")
else:
    if not os.path.exists("/content/almaher"):
        !git clone -q --depth 1 -b {BRANCH} {REPO} /content/almaher
    CODE_DIR = "/content/almaher/training"
os.chdir(CODE_DIR)
!pip -q install -r requirements.txt
!python -m pytest -q tests
"""),
    MD("""## ٣. البيانات

ينزّل كل آية بملف، يحوّلها لـ 16 kHz، ويكتب لكل آية حروفها وأحكامها.
لـ ١١ قارئ كامل القرآن: حوالي ٢٠٠–٢٧٠ ساعة صوت، ١٥–٢٠ GB، والتنزيل ياخذ تقريباً ساعة.
**اقرأ شروط الموقع قبل الاستخدام** (شوف README)."""),
    CODE("""if SMOKE_TEST:
    !python scripts/make_synthetic.py --out {DATA}/syn --ayat 1:1-7 112:1-4 113:1-5 114:1-6 --reciters 2 --takes 2
    locals_ = " ".join(f"{os.path.basename(d)}:{d}" for d in sorted(glob.glob(f"{DATA}/syn/*")))
    !python -m almaher_asr.prepare_data --out {DATA} --local {locals_} --test-reciters rec1_t1 --dev-frac 0.1
else:
    !python -m almaher_asr.prepare_data --out {DATA} --everyayah {" ".join(TRAIN_RECITERS + TEST_RECITERS)} \\
        --surahs {SURAHS} --test-reciters {" ".join(TEST_RECITERS)} --workers 16
print(open(f"{DATA}/stats.json").read())
"""),
    MD("""## ٤. التدريب

على T4: تقريباً ١٥–٢٠ دقيقة لكل دورة (epoch) لـ ٢٠٠ ساعة صوت، يعني ٨–١٠ ساعات لـ ٣٠ دورة.
إذا انقطع، شغّل هاي الخلية مرة ثانية وهي تكمل من `last.pt`.
الرقم المهم بالسجل هو `dev PER` (نسبة خطأ الحروف) — كل ما نزل أحسن."""),
    CODE("""extra = "--preset tiny --max-steps 300 --warmup 50 --lr 3e-3 --eval-every 150 --batch-sec 60 --no-augment" if SMOKE_TEST \\
        else f"--preset {PRESET} --epochs {EPOCHS} --amp --workers 2" + (f" --noise-dir {NOISE_DIR}" if NOISE_DIR else "")
resume = f"--resume {RUN}/last.pt" if os.path.exists(f"{RUN}/last.pt") else ""
!python -m almaher_asr.train --train {DATA}/train.jsonl --dev {DATA}/dev.jsonl --out {RUN} {extra} {resume}
"""),
    MD("## ٥. التصدير لـ ONNX (عادي + INT8) والقياس على قرّاء ما سمعهم النموذج"),
    CODE("""!python -m almaher_asr.export --ckpt {RUN}/best.pt --out {EXPORT}
!python scripts/build_phoneme_table.py --out {EXPORT}/phonemes.json --tags
!python -m almaher_asr.onnx_eval --onnx {EXPORT}/almaher_stream.int8.onnx --manifest {DATA}/test.jsonl --limit 400
"""),
    MD("""## ٦. قياس السرعة (التأخير)

هذا يقيس على معالج Colab. الهاتف المتوسط أبطأ تقريباً ٢–٤ مرات، فاضرب `model_ms` بهالرقم."""),
    CODE("""!python -m almaher_asr.bench --onnx {EXPORT}/almaher_stream.int8.onnx --threads 1 2"""),
    MD("""## ٧. (اختياري) رؤوس أحكام التجويد

بعد ما يخلص التدريب الأول: نستخرج مواضع الغنة والقلقلة والتفخيم من المحاذاة، ونكمل تدريب قصير يعلّم النموذج يحسّهن.
ينفع أكثر إذا ضفت تسجيلات بيها أخطاء حقيقية (طلاب) — شوف README."""),
    CODE("""DO_TAJWEED_HEADS = False
if DO_TAJWEED_HEADS:
    !python -m almaher_asr.align --model {RUN}/best.pt --manifest {DATA}/train.jsonl --labels {DATA}/tajweed_train.jsonl
    !python -m almaher_asr.train --train {DATA}/train.jsonl --dev {DATA}/dev.jsonl --out {RUN}_tajweed \\
        --resume {RUN}/best.pt --tajweed-labels {DATA}/tajweed_train.jsonl --epochs 3 --lr 3e-4 --warmup 200 --amp
    !python -m almaher_asr.export --ckpt {RUN}_tajweed/best.pt --out {EXPORT}_tajweed
"""),
    MD("""## ٨. جرّب على تسجيلك

ارفع ملف صوت (wav/mp3/m4a) لآية وحدة، واكتب رقم السورة والآية."""),
    CODE("""TRY_AUDIO = ""          # e.g. "/content/my_fatiha_2.m4a"
TRY_AYAH = "1:2"
if TRY_AUDIO:
    !ffmpeg -nostdin -loglevel error -y -i "{TRY_AUDIO}" -ac 1 -ar 16000 /content/try.wav
    !python -m almaher_asr.align --model {RUN}/best.pt --audio /content/try.wav --ayah {TRY_AYAH}
"""),
    MD("""## ٩. إرسال النموذج

هاي الخلية تسوي ملف `almaher_model_<RUN>.zip` بمجلد Drive `almaher_model`.
دزّلي رابط الملف (مشاركة: أي شخص عنده الرابط) أو ارفعه بالمحادثة. التطبيق جاهز له: نحط ملفاته الثلاثة بمجلد models/ بالموقع ويشتغل."""),
    CODE("""import shutil
zip_path = shutil.make_archive(os.path.join(WORK, f"almaher_model_{RUN_NAME}"), "zip", EXPORT)
print(zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB")
print(open(os.path.join(EXPORT, "almaher_stream.json")).read()[:600])
"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "almaher_train_colab.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
nbf.write(nb, out)
print(os.path.abspath(out))
