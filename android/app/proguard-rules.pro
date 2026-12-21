# The app has no reflection-based code; the default Android rules are enough.
# Strip debug logging from release builds.
-assumenosideeffects class android.util.Log {
    public static int d(...);
    public static int v(...);
}
