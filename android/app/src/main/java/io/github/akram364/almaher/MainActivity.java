package io.github.akram364.almaher;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.HapticFeedbackConstants;
import android.view.View;
import android.view.ViewGroup;
import android.view.ViewTreeObserver;
import android.view.Window;
import android.view.WindowManager;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ServiceWorkerClient;
import android.webkit.ServiceWorkerController;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import androidx.webkit.WebViewAssetLoader;
import androidx.webkit.WebViewCompat;
import androidx.webkit.WebViewFeature;

import org.json.JSONObject;

/**
 * الماهر on Android: the web app (its look is unchanged) inside a locked-down WebView,
 * plus the things a phone app should do: splash screen, matching system bar colours,
 * haptic feedback, the back button, keeping the screen on, and voice tasmee through the
 * phone's speech recogniser.
 */
public class MainActivity extends Activity {

    private static final int SPLASH_MAX_MS = 2500;

    /** Small helpers added to the page once it has loaded: haptics and live bar colours. */
    private static final String PAGE_HELPERS =
            "(function(){if(window.__almaherApp)return;window.__almaherApp=1;var A=window.AlmaherApp;if(!A)return;"
            + "var send=function(o){try{A.postMessage(JSON.stringify(o))}catch(e){}};"
            + "document.documentElement.classList.add('android-app');"
            + "document.addEventListener('click',function(e){var t=e.target&&e.target.closest&&"
            + "e.target.closest('button,[role=button],a,label,select,summary,.mk');if(t)send({cmd:'haptic'})},true);"
            + "var m=document.querySelector('meta[name=theme-color]'),last='';"
            + "var push=function(){var c=m&&m.content;if(c&&c!==last){last=c;send({cmd:'theme',color:c})}};"
            + "if(m){push();new MutationObserver(push).observe(m,{attributes:true})}})();";

    /** Back button, step 1: let the page close an open dialog or the reading view (as Esc does). */
    private static final String BACK_SCRIPT =
            "(function(){var s=function(){return document.body.className+'|'+document.querySelectorAll('[hidden]').length};"
            + "var a=s();document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));"
            + "return s()!==a?'1':''})()";

    private final Handler handler = new Handler(Looper.getMainLooper());
    private WebView web;
    private WebViewAssetLoader assets;
    private SpeechBridge speech;
    private boolean contentReady;
    private boolean triedOffline;
    private boolean clearHistoryOnLoad;
    private long lastBackPress;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        Window window = getWindow();
        // Mushaf apps keep the screen on while reading and reciting.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setBarColor(getColor(R.color.splash));

        if (BuildConfig.DEBUG) WebView.setWebContentsDebuggingEnabled(true);

        web = new WebView(this);
        web.setBackgroundColor(getColor(R.color.splash));
        web.setLayoutParams(new ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(web);
        holdSplash();

        assets = new WebViewAssetLoader.Builder()
                .setDomain(HostPolicy.ASSET_HOST)
                .addPathHandler("/assets/", new WebViewAssetLoader.AssetsPathHandler(this))
                .build();
        speech = new SpeechBridge(this, this::runJs);

        configureWebView();
        installBridges();

        removeOldRecitationModel();

        if (savedInstanceState != null) web.restoreState(savedInstanceState);
        if (web.getUrl() == null) web.loadUrl(HostPolicy.HOME_URL);
    }

    /** Version 1.0.5 could download a recitation model (about 57 MB); it is no longer used, so free the space. */
    private void removeOldRecitationModel() {
        final java.io.File dir = new java.io.File(getFilesDir(), "models");
        if (!dir.exists()) return;
        new Thread(() -> {
            java.io.File[] files = dir.listFiles();
            if (files != null) for (java.io.File f : files) f.delete();
            dir.delete();
        }, "cleanup").start();
    }

    /** Keep the splash screen up until the page shows (at most a few seconds). */
    private void holdSplash() {
        final View content = findViewById(android.R.id.content);
        content.getViewTreeObserver().addOnPreDrawListener(new ViewTreeObserver.OnPreDrawListener() {
            @Override
            public boolean onPreDraw() {
                if (!contentReady) return false;
                content.getViewTreeObserver().removeOnPreDrawListener(this);
                return true;
            }
        });
        handler.postDelayed(this::markContentReady, SPLASH_MAX_MS);
    }

    private void markContentReady() {
        if (contentReady) return;
        contentReady = true;
        View content = findViewById(android.R.id.content);
        if (content != null) content.invalidate();
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void configureWebView() {
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        // Lock down what pages can reach.
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setGeolocationEnabled(false);
        s.setJavaScriptCanOpenWindowsAutomatically(false);
        s.setSupportMultipleWindows(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setSafeBrowsingEnabled(true);
        // Keep the design exactly as on the web, whatever the phone's font size.
        s.setTextZoom(100);
        s.setSupportZoom(false);
        s.setBuiltInZoomControls(false);
        s.setDisplayZoomControls(false);
        s.setUserAgentString(s.getUserAgentString() + " AlmaherAndroid/" + BuildConfig.VERSION_NAME);

        web.setWebViewClient(new AppClient());
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(PermissionRequest request) {
                // The page never needs camera or microphone streams: voice tasmee goes through the app.
                request.deny();
            }
        });

        // The web app's service worker (offline cache) follows the same rules.
        ServiceWorkerController sw = ServiceWorkerController.getInstance();
        sw.getServiceWorkerWebSettings().setAllowFileAccess(false);
        sw.getServiceWorkerWebSettings().setAllowContentAccess(false);
        sw.setServiceWorkerClient(new ServiceWorkerClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebResourceRequest request) {
                return filter(request);
            }
        });
    }

    /**
     * The page talks to the app through two objects that only exist for the app's own pages:
     * RafeeqNative (voice tasmee, the name the web app already uses) and AlmaherApp (haptics, colours).
     */
    private void installBridges() {
        if (!WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) return;
        WebViewCompat.addWebMessageListener(web, "RafeeqNative", HostPolicy.APP_ORIGINS,
                (view, message, sourceOrigin, isMainFrame, replyProxy) -> {
                    if (isMainFrame && message.getData() != null) speech.onMessage(message.getData());
                });
        WebViewCompat.addWebMessageListener(web, "AlmaherApp", HostPolicy.APP_ORIGINS,
                (view, message, sourceOrigin, isMainFrame, replyProxy) -> {
                    if (isMainFrame && message.getData() != null) onAppMessage(message.getData());
                });
    }

    private void onAppMessage(String data) {
        try {
            JSONObject o = new JSONObject(data);
            String cmd = o.optString("cmd");
            if ("haptic".equals(cmd)) {
                web.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP);
            } else if ("theme".equals(cmd)) {
                setBarColor(Color.parseColor(o.optString("color").trim()));
            }
        } catch (Exception ignored) {
        }
    }

    private void setBarColor(int color) {
        Window w = getWindow();
        w.setStatusBarColor(color);
        w.setNavigationBarColor(color);
        boolean light = Color.luminance(color) > 0.6f;
        WindowInsetsControllerCompat c = WindowCompat.getInsetsController(w, w.getDecorView());
        c.setAppearanceLightStatusBars(light);
        c.setAppearanceLightNavigationBars(light);
    }

    /** Runs a script in the page, only while the app's own page is showing. */
    private void runJs(String script) {
        if (web == null) return;
        String url = web.getUrl();
        if (url == null || !HostPolicy.isAppPage(Uri.parse(url))) return;
        web.evaluateJavascript(script, null);
    }

    /** Allow only HTTPS requests to the app's own site, its bundled copy and its known data hosts. */
    private WebResourceResponse filter(WebResourceRequest request) {
        Uri u = request.getUrl();
        String scheme = u.getScheme();
        if ("data".equals(scheme) || "blob".equals(scheme)) return null;
        if (!"https".equals(scheme)) return HostPolicy.blocked();
        String host = u.getHost();
        if (HostPolicy.ASSET_HOST.equals(host)) {
            WebResourceResponse r = assets.shouldInterceptRequest(u);
            return r != null ? r : HostPolicy.blocked();
        }
        return HostPolicy.isAllowedHost(host) ? null : HostPolicy.blocked();
    }

    private void openExternally(Uri u) {
        String scheme = u.getScheme();
        if (!"https".equals(scheme) && !"http".equals(scheme) && !"mailto".equals(scheme)) return;
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, u).addCategory(Intent.CATEGORY_BROWSABLE));
        } catch (ActivityNotFoundException e) {
            Toast.makeText(this, R.string.cannot_open, Toast.LENGTH_SHORT).show();
        }
    }

    private final class AppClient extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            return filter(request);
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri u = request.getUrl();
            if (HostPolicy.isAppPage(u)) return false;
            // Any other site opens in the phone's browser, never inside the app.
            if (request.hasGesture()) openExternally(u);
            return true;
        }

        @Override
        public void onPageCommitVisible(WebView view, String url) {
            markContentReady();
        }

        @Override
        public void onPageFinished(WebView view, String url) {
            markContentReady();
            if (clearHistoryOnLoad) {
                clearHistoryOnLoad = false;
                view.clearHistory();
            }
            if (url == null || !HostPolicy.isAppPage(Uri.parse(url))) return;
            view.evaluateJavascript(PAGE_HELPERS, null);
            if (speech.available()) view.evaluateJavascript("window.nativeReady&&window.nativeReady()", null);
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
            // The site couldn't be reached and nothing is cached yet: open the copy inside the APK.
            if (request.isForMainFrame() && !triedOffline
                    && HostPolicy.SITE_HOST.equals(request.getUrl().getHost())) {
                triedOffline = true;
                clearHistoryOnLoad = true;
                view.loadUrl(HostPolicy.OFFLINE_URL);
            }
        }

        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            // The page's process was stopped by the system: start again cleanly instead of crashing.
            ViewGroup parent = (ViewGroup) view.getParent();
            if (parent != null) parent.removeView(view);
            view.destroy();
            if (view == web) web = null;
            recreate();
            return true;
        }
    }

    @Override
    public void onBackPressed() {
        if (web == null) {
            super.onBackPressed();
            return;
        }
        web.evaluateJavascript(BACK_SCRIPT, closed -> {
            if ("\"1\"".equals(closed)) return;
            if (web != null && web.canGoBack()) {
                web.goBack();
                return;
            }
            long now = SystemClock.uptimeMillis();
            if (now - lastBackPress < 2000) {
                finish();
            } else {
                lastBackPress = now;
                Toast.makeText(this, R.string.press_back_again, Toast.LENGTH_SHORT).show();
            }
        });
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == SpeechBridge.PERMISSION_REQUEST) {
            speech.onPermissionResult(grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED);
        }
    }

    @Override
    protected void onPause() {
        // The microphone is never used in the background. The reciter keeps playing.
        if (speech != null) speech.pause();
        super.onPause();
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (web != null) web.saveState(outState);
    }

    @Override
    protected void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        if (speech != null) speech.destroy();
        if (web != null) {
            web.stopLoading();
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
