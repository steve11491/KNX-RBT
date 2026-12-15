import org.gradle.api.tasks.compile.JavaCompile

plugins {
    id("com.android.application")
}

val nativeDir = rootProject.layout.projectDirectory.dir("runtime/gradle-native")
val modelDir = rootProject.layout.projectDirectory.dir("../kws-training/models/20261209/stage_12db")
val modelFiles = listOf(
    "encoder-trained-chunk-8-left-64.onnx",
    "decoder-trained-chunk-8-left-64.onnx",
    "joiner-trained-chunk-8-left-64.onnx",
    "tokens.txt", "keywords_two.txt", "export-info.json"
)

val checkInputs by tasks.registering {
    group = "verification"
    description = "Check downloaded native dependencies and tracked KWS model files."
    doLast {
        val required = modelFiles.map { modelDir.file(it).asFile } + listOf(
            nativeDir.file("include/sherpa-c-api.h").asFile,
            nativeDir.file("lib/arm64-v8a/libsherpa-onnx-c-api.so").asFile,
            nativeDir.file("lib/arm64-v8a/libonnxruntime.so").asFile,
            nativeDir.file("lib/arm64-v8a/librknnrt.so").asFile
        )
        check(required.all { it.isFile }) {
            "Missing KWS inputs. Run python prepare_gradle.py from tools/kws-android first.\n" +
                required.filterNot { it.isFile }.joinToString("\n")
        }
    }
}

val stageWakeModels by tasks.registering(Sync::class) {
    dependsOn(checkInputs)
    from(modelDir) { include(modelFiles) }
    into(layout.buildDirectory.dir("generated/wakeAssets/model"))
}

android {
    namespace = "com.knx.wakeupdemo"
    compileSdk = 34
    buildToolsVersion = "34.0.0"
    ndkVersion = "27.2.12479018" // r27c, matching the original JNI build

    defaultConfig {
        applicationId = "com.knx.wakeupdemo"
        minSdk = 24
        targetSdk = 32 // The deployed RK3588 uses Android 12.
        versionCode = 20261214
        versionName = "0.3.1"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += "-DKNX_NATIVE_DIR=${nativeDir.asFile.invariantSeparatorsPath}" }
        }
    }

    sourceSets {
        getByName("main") {
            manifest.srcFile("AndroidManifest.xml")
            java.setSrcDirs(listOf("java"))
            res.setSrcDirs(listOf("res"))
            assets.setSrcDirs(listOf(layout.buildDirectory.dir("generated/wakeAssets")))
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    externalNativeBuild {
        cmake {
            path = rootProject.file("CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildTypes {
        getByName("debug") {
            // Keep the existing local test identity when this optional key is present.
            val existingKey = rootProject.file("runtime/debug.keystore")
            if (existingKey.isFile) {
                signingConfigs.getByName("debug") {
                    storeFile = existingKey
                    storePassword = "android"
                    keyAlias = "androiddebugkey"
                    keyPassword = "android"
                }
            }
        }
        getByName("release") {
            isMinifyEnabled = false
            // Release signing is intentionally supplied by the developer locally.
        }
    }
    packaging {
        jniLibs.useLegacyPackaging = true
        // Preserve the verified publisher binaries instead of stripping them a second time.
        jniLibs.keepDebugSymbols += setOf(
            "**/libsherpa-onnx-c-api.so", "**/libonnxruntime.so", "**/librknnrt.so"
        )
        resources.excludes += setOf("META-INF/DEPENDENCIES", "META-INF/LICENSE*")
    }
}

tasks.named("preBuild") { dependsOn(stageWakeModels) }
// Historical 0.2.0 classifier/replay code is not part of the 0.3.1 App.
tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    exclude(
        "com/knx/wakeupdemo/CommandCapture.java",
        "com/knx/wakeupdemo/DebugReplay.java",
        "com/knx/wakeupdemo/NativeCommands.java"
    )
}
tasks.configureEach {
    if (name.startsWith("configureCMake")) dependsOn(checkInputs)
}
