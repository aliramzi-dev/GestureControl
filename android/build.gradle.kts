// Platform APIs only (Camera2, LocalServerSocket): no AndroidX, no network permission.
plugins {
    id("com.android.application") version "8.7.2"
    id("org.jetbrains.kotlin.android") version "2.0.21"
}

android {
    namespace = "com.gesturecontrol.cam"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.gesturecontrol.cam"
        minSdk = 26
        targetSdk = 35
        versionCode = 3
        versionName = "1.2"
    }
    buildTypes {
        // debug-signed release-style build: adb install works, no keystore to manage
        getByName("debug") { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
