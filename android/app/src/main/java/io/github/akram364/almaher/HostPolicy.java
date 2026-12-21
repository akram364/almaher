package io.github.akram364.almaher;

import android.net.Uri;
import android.webkit.WebResourceResponse;

import java.io.ByteArrayInputStream;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Set;

/** Which addresses the app may load. Everything else is blocked. */
final class HostPolicy {
    private HostPolicy() {}

    /** The live web app on GitHub Pages. */
    static final String SITE_HOST = "akram364.github.io";
    static final String SITE_PATH = "/almaher";
    static final String HOME_URL = "https://akram364.github.io/almaher/";

    /** The copy of the web app bundled inside the APK (used only if the site can't be reached). */
    static final String ASSET_HOST = "appassets.androidplatform.net";
    static final String OFFLINE_URL = "https://appassets.androidplatform.net/assets/www/index.html";

    /** Pages that may talk to the app (microphone, haptics, colours). */
    static final Set<String> APP_ORIGINS = Collections.unmodifiableSet(new HashSet<>(java.util.Arrays.asList(
            "https://" + SITE_HOST,
            "https://" + ASSET_HOST)));

    /**
     * Hosts the web app loads data from: fonts, Quran page fonts, tafsir and the reciters' audio.
     * A sub-domain of a listed host is allowed too. To use a new audio or data source in the
     * web app, add its host here and build a new APK.
     */
    private static final String[] ALLOWED_HOSTS = {
            SITE_HOST,
            "fonts.googleapis.com",
            "fonts.gstatic.com",
            "cdn.jsdelivr.net",
            "api.alquran.cloud",
            "alquran.cloud",
            "islamic.network",
            "mp3quran.net",
            "everyayah.com",
            "quranicaudio.com",
            "qurancdn.com",
            "quran.com",
    };

    static boolean isAppPage(Uri u) {
        if (u == null || !"https".equals(u.getScheme())) return false;
        String host = u.getHost();
        if (ASSET_HOST.equals(host)) return true;
        String path = u.getPath() == null ? "" : u.getPath();
        return SITE_HOST.equals(host) && (path.equals(SITE_PATH) || path.startsWith(SITE_PATH + "/"));
    }

    static boolean isAllowedHost(String host) {
        if (host == null) return false;
        host = host.toLowerCase(java.util.Locale.ROOT);
        for (String h : ALLOWED_HOSTS) {
            if (host.equals(h) || host.endsWith("." + h)) return true;
        }
        return false;
    }

    static WebResourceResponse blocked() {
        return new WebResourceResponse("text/plain", "utf-8", 403, "Blocked by app",
                new HashMap<>(), new ByteArrayInputStream(new byte[0]));
    }
}
