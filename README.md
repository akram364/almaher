# الماهر — تطبيق أندرويد

هذا الفرع فيه مشروع تطبيق الأندرويد لـ «الماهر». التطبيق يفتح موقع الماهر
(https://akram364.github.io/almaher/) داخل تطبيق حقيقي، فكل تحديث على الموقع يوصل للتطبيق بدون
تنصيب جديد، وبداخله نسخة من الموقع تشتغل حتى أول مرة بدون إنترنت.

## تنزيل التطبيق على الهاتف

صفحة الإصدارات: https://github.com/akram364/almaher/releases/latest
رابط مباشر للملف: https://github.com/akram364/almaher/releases/latest/download/almaher.apk
نزّل `almaher.apk` وافتحه. أندرويد راح يطلب السماح بتنصيب التطبيقات من هذا المصدر؛ اسمح به مرة وحدة.

## كيف ينبني ملف APK

كل push على هذا الفرع يبني التطبيق على GitHub (ملف `.github/workflows/android.yml`).
حتى ينشر نسخة موقّعة بالإصدارات، لازم يكون بالريبو سر (secret) اسمه `ALMAHER_KEY_PASSWORD`
فيه كلمة سر طويلة من اختيارك:
Settings ← Secrets and variables ← Actions ← New repository secret.
أول بناء يصنع مفتاح التوقيع ويحفظه بالريبو مشفّراً بهذي الكلمة، وكل الإصدارات بعده تتوقّع بنفس
المفتاح فتتحدّث فوق بعضها. احتفظ بكلمة السر؛ إذا ضاعت يصير لازم مفتاح جديد وتنصيب جديد.

## فتح المشروع بـ Android Studio

1. File ← Open واختر مجلد `android`.
2. انتظر Gradle يخلص المزامنة (أول مرة ينزّل Android SDK والمكتبات).
3. وصّل الهاتف (Developer options ← USB debugging) واضغط Run ▶.

النسخة اللي تنبني محلياً هي نسخة debug باسم «الماهر» وتنصب جنب نسخة الإصدار بدون ما تمسحها.

## فتح المشروع بـ VS Code

1. ثبّت JDK 17 و Android SDK (أسهل طريقة: ثبّت Android Studio مرة وحدة، أو أدوات command-line
   tools)، وحط مسار الـ SDK بمتغير `ANDROID_HOME` أو بملف `android/local.properties`
   (`sdk.dir=...`).
2. افتح مجلد الريبو بـ VS Code ووافق على الإضافات المقترحة (Java و Gradle).
3. شغّل المهمة **Build debug APK** (Ctrl+Shift+B)، أو من الطرفية:
   `cd android && ./gradlew assembleDebug`
   الملف يطلع بـ `android/app/build/outputs/apk/debug/`.
4. المهمة **Install on connected phone** تنصّبه على هاتف موصول بـ USB.

## ترتيب الملفات

- `android/app/src/main/java/.../MainActivity.java` — نافذة التطبيق: شاشة البداية، ألوان الشريط،
  الاهتزاز الخفيف، زر الرجوع، إبقاء الشاشة شغالة، وقواعد الأمان.
- `SpeechBridge.java` — التسميع بالصوت عن طريق خدمة التعرّف على الكلام بالهاتف (العربية).
- `HostPolicy.java` — المواقع المسموح للتطبيق يحمّل منها (الخطوط، صفحات المصحف، التفسير، القرّاء).
  إذا ضفت للموقع مصدر صوت جديد من موقع ثاني، ضيف اسمه هنا وابنِ نسخة جديدة.
- مهمة Gradle اسمها `syncWeb` تنزّل آخر نسخة من ملفات الموقع (فرع `main-4dudjs`) قبل كل بناء.

## التسميع بنموذج التلاوة (بلا إنترنت)

التطبيق يستعمل نموذج تلاوة مفتوح
([tarteel-ai/whisper-base-ar-quran](https://huggingface.co/tarteel-ai/whisper-base-ar-quran)، رخصة Apache-2.0)
يشتغل على الهاتف نفسه عن طريق [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (رخصة MIT).
النموذج (حوالي 57 ميغا) ينزل مرة وحدة أول ما تستعمل التسميع، من إصدار `quran-model-v1` بهذا الريبو،
ويتأكد التطبيق من بصمته (SHA-256) قبل استعماله. ملف `.github/workflows/quran-model.yml` هو اللي يحوّله.
ضغطة طويلة على زر المايك تبدّل بين نموذج التلاوة و Google.
