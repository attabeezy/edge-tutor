// Thin JNI bridge: com.edgetutor.mnn.llm.MnnNativeBridge -> MNN Llm C++ API
#include <jni.h>
#include <android/log.h>
#include <string>
#include <sstream>
#include <streambuf>
#include <atomic>
#include <unordered_map>
#include <functional>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <vector>

#include "llm/llm.hpp"
#include "MNN/expr/ExprCreator.hpp"

#define TAG "EdgeTutorJNI"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__)

using namespace MNN::Transformer;

namespace {
constexpr int WARM_UP_MAX_NEW_TOKENS = 8;
constexpr int DEFAULT_MAX_NEW_TOKENS = 2048;
constexpr int64_t FINISH_REASON_EOP = 0;
constexpr int64_t FINISH_REASON_MAX_TOKENS = 1;
constexpr int64_t FINISH_REASON_LISTENER_STOPPED = 2;

// Mirrors MNN Chat: the selected model package owns the generation limit.
// The bridge decodes one token at a time for streaming, so MNN's config limit
// must be read explicitly rather than replaced with an app-specific constant.
int configuredMaxNewTokens(Llm* llm) {
    if (!llm) return DEFAULT_MAX_NEW_TOKENS;
    const std::string config = llm->dump_config();
    const std::string key = "\"max_new_tokens\"";
    const auto keyPos = config.find(key);
    if (keyPos == std::string::npos) return DEFAULT_MAX_NEW_TOKENS;
    const auto colonPos = config.find(':', keyPos + key.size());
    if (colonPos == std::string::npos) return DEFAULT_MAX_NEW_TOKENS;
    const char* value = config.c_str() + colonPos + 1;
    while (*value && std::isspace(static_cast<unsigned char>(*value))) ++value;
    const long parsed = std::strtol(value, nullptr, 10);
    return parsed > 0 && parsed <= INT32_MAX ? static_cast<int>(parsed) : DEFAULT_MAX_NEW_TOKENS;
}
}

static void restoreAndroidSteppingStatusIfNeeded(Llm* llm) {
    if (!llm) return;
    auto* context = llm->getContext();
    if (!context) return;
    if (context->status == MNN::Transformer::LlmStatus::MAX_TOKENS_FINISHED ||
        context->status == MNN::Transformer::LlmStatus::NORMAL_FINISHED) {
        auto* mutableContext = const_cast<MNN::Transformer::LlmContext*>(context);
        mutableContext->status = MNN::Transformer::LlmStatus::RUNNING;
    }
}

static void logLongMessage(android_LogPriority priority,
                           const char* prefix,
                           const std::string& message) {
    if (message.empty()) {
        __android_log_print(priority, TAG, "%s<empty>", prefix);
        return;
    }
    constexpr size_t kChunkSize = 3500;
    for (size_t offset = 0; offset < message.size(); offset += kChunkSize) {
        std::string chunk = message.substr(offset, kChunkSize);
        __android_log_print(priority, TAG, "%s%s", prefix, chunk.c_str());
    }
}

// ---------------------------------------------------------------------------
// Custom streambuf that calls Kotlin MnnProgressListener.onProgress per write
// ---------------------------------------------------------------------------
class KotlinCallbackBuf : public std::streambuf {
public:
    KotlinCallbackBuf(JNIEnv* env, jobject listener, jmethodID onProgress)
        : env_(env), listener_(listener), onProgress_(onProgress) {}

    bool isStopped() const { return stopped_; }
    bool isEop() const { return eop_; }

    void flushPending() {
        if (!utf8Buffer_.empty()) {
            emitChunk(utf8Buffer_);
            utf8Buffer_.clear();
        }
    }

protected:
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (stopped_ || !s || n <= 0) return n;
        processUtf8(s, static_cast<size_t>(n));
        return n;
    }

    int overflow(int c) override {
        if (c != EOF) {
            char ch = static_cast<char>(c);
            xsputn(&ch, 1);
        }
        return c;
    }

private:
    static int utf8CharLength(unsigned char byte) {
        if ((byte & 0x80) == 0) return 1;
        if ((byte & 0xE0) == 0xC0) return 2;
        if ((byte & 0xF0) == 0xE0) return 3;
        if ((byte & 0xF8) == 0xF0) return 4;
        return 0;
    }

    void processUtf8(const char* s, size_t len) {
        utf8Buffer_.append(s, len);
        size_t i = 0;
        std::string completeChars;
        while (i < utf8Buffer_.size()) {
            int charLen = utf8CharLength(static_cast<unsigned char>(utf8Buffer_[i]));
            if (charLen == 0) {
                // Drop invalid leading byte rather than handing invalid modified UTF-8 to JNI.
                i += 1;
                continue;
            }
            if (i + static_cast<size_t>(charLen) > utf8Buffer_.size()) break;
            completeChars.append(utf8Buffer_, i, static_cast<size_t>(charLen));
            i += static_cast<size_t>(charLen);
        }
        utf8Buffer_ = utf8Buffer_.substr(i);
        if (!completeChars.empty()) emitChunk(completeChars);
    }

    void emitChunk(const std::string& rawChunk) {
        if (stopped_ || rawChunk.empty()) return;
        const size_t eopPos = rawChunk.find("<eop>");
        std::string chunk = rawChunk;
        if (eopPos != std::string::npos) {
            eop_ = true;
            chunk = rawChunk.substr(0, eopPos);
        }
        if (chunk.empty() || !listener_ || !onProgress_) return;
        jstring jtoken = env_->NewStringUTF(chunk.c_str());
        jboolean stop = env_->CallBooleanMethod(listener_, onProgress_, jtoken);
        env_->DeleteLocalRef(jtoken);
        if (stop) stopped_ = true;
    }

    JNIEnv*   env_;
    jobject   listener_;
    jmethodID onProgress_;
    bool      stopped_ = false;
    bool      eop_ = false;
    std::string utf8Buffer_;
};

// ---------------------------------------------------------------------------
// Helper: build a java.util.HashMap<String, Long> from a flat key/value list
// ---------------------------------------------------------------------------
static jobject buildMetricsMap(JNIEnv* env,
                                int64_t prompt_len, int64_t decode_len,
                                int64_t prefill_us, int64_t decode_us,
                                int64_t finish_reason = FINISH_REASON_EOP) {
    jclass    hmClass  = env->FindClass("java/util/HashMap");
    jmethodID hmInit   = env->GetMethodID(hmClass, "<init>", "()V");
    jmethodID hmPut    = env->GetMethodID(hmClass, "put",
                             "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    jclass    lngClass = env->FindClass("java/lang/Long");
    jmethodID lngInit  = env->GetMethodID(lngClass, "<init>", "(J)V");

    jobject map = env->NewObject(hmClass, hmInit);
    auto put = [&](const char* key, int64_t val) {
        jstring k = env->NewStringUTF(key);
        jobject v = env->NewObject(lngClass, lngInit, val);
        env->CallObjectMethod(map, hmPut, k, v);
        env->DeleteLocalRef(k);
        env->DeleteLocalRef(v);
    };
    put("prompt_len",   prompt_len);
    put("decode_len",   decode_len);
    put("prefill_time", prefill_us);
    put("decode_time",  decode_us);
    put("finish_reason", finish_reason);
    return map;
}

static int64_t finishReason(const KotlinCallbackBuf& callback, int generated,
                            int maxNewTokens) {
    if (callback.isStopped()) return FINISH_REASON_LISTENER_STOPPED;
    if (!callback.isEop() && generated >= maxNewTokens) {
        return FINISH_REASON_MAX_TOKENS;
    }
    return FINISH_REASON_EOP;
}

// ---------------------------------------------------------------------------
// JNI methods — names match com.edgetutor.mnn.llm.MnnNativeBridge (object)
// ---------------------------------------------------------------------------
extern "C" {

// MnnNativeBridge.initSession(modelDir: String, configJson: String): Long
JNIEXPORT jlong JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_initSession(JNIEnv* env, jclass /*cls*/,
                                                        jstring jModelDir,
                                                        jstring jConfigJson) {
    const char* modelDir  = env->GetStringUTFChars(jModelDir,  nullptr);
    const char* configJson = env->GetStringUTFChars(jConfigJson, nullptr);

    std::string configPath = std::string(modelDir) + "/config.json";
    LOGD("initSession: loading from %s", configPath.c_str());

    Llm* llm = Llm::createLLM(configPath);
    env->ReleaseStringUTFChars(jModelDir,  modelDir);

    if (!llm) {
        LOGE("initSession: Llm::createLLM returned null");
        env->ReleaseStringUTFChars(jConfigJson, configJson);
        return 0L;
    }

    // Apply caller-supplied config overrides (e.g., enable_thinking=false)
    if (configJson && configJson[0] != '\0' &&
        !(configJson[0] == '{' && configJson[1] == '}')) {
        llm->set_config(std::string(configJson));
    }
    env->ReleaseStringUTFChars(jConfigJson, configJson);

    const std::string effectiveConfig = llm->dump_config();
    LOGD("initSession: effective config flags is_visual=%d has_deepstack=%d",
         effectiveConfig.find("\"is_visual\":true") != std::string::npos,
         effectiveConfig.find("\"has_deepstack\":true") != std::string::npos);

    if (!llm->load()) {
        LOGE("initSession: llm->load() failed");
        logLongMessage(ANDROID_LOG_ERROR, "initSession: MNN load log: ", llm->getLog());
        Llm::destroy(llm);
        return 0L;
    }

    LOGD("initSession: success, ptr=%p", llm);
    return reinterpret_cast<jlong>(llm);
}

// MnnNativeBridge.submitPrompt(...): Map<String, Long>
JNIEXPORT jobject JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_submitPrompt(JNIEnv* env, jclass /*cls*/,
                                                          jlong sessionPtr,
                                                          jstring jPrompt,
                                                          jboolean keepHistory,
                                                          jobject progressListener) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (!llm) {
        LOGE("submitPrompt: null session pointer");
        return buildMetricsMap(env, 0, 0, 0, 0);
    }

    const char* prompt = env->GetStringUTFChars(jPrompt, nullptr);
    std::string promptStr(prompt);
    env->ReleaseStringUTFChars(jPrompt, prompt);

    // Reset KV cache for single-turn mode (keepHistory=false)
    if (!keepHistory) {
        llm->reset();
    }

    // Resolve the onProgress(String?):Boolean method on the listener
    jmethodID onProgress = nullptr;
    if (progressListener) {
        jclass lClass = env->GetObjectClass(progressListener);
        onProgress = env->GetMethodID(lClass, "onProgress", "(Ljava/lang/String;)Z");
        if (!onProgress) {
            LOGE("submitPrompt: MnnProgressListener.onProgress method not found");
        }
    }

    // Tokenise the pre-formatted prompt (avoids double chat-template application)
    std::vector<int> inputIds = llm->tokenizer_encode(promptStr);

    // Build the streaming ostream backed by our Kotlin callback
    KotlinCallbackBuf cbBuf(env, progressListener, onProgress);
    std::ostream os(&cbBuf);

    llm->response(inputIds, &os, "<eop>", 0);
    restoreAndroidSteppingStatusIfNeeded(llm);
    int generated = 0;
    while (!cbBuf.isStopped() && !cbBuf.isEop() && generated < WARM_UP_MAX_NEW_TOKENS) {
        llm->generate(1);
        generated++;
        restoreAndroidSteppingStatusIfNeeded(llm);
    }
    cbBuf.flushPending();

    // Signal EOP to the Kotlin side (null token = generation complete)
    if (progressListener && onProgress) {
        env->CallBooleanMethod(progressListener, onProgress, nullptr);
    }

    // Collect timing metrics
    const LlmContext* ctx = llm->getContext();
    int64_t prompt_len  = ctx ? ctx->prompt_len  : 0;
    int64_t decode_len  = ctx ? ctx->gen_seq_len : 0;
    int64_t prefill_us  = ctx ? ctx->prefill_us  : 0;
    int64_t decode_us   = ctx ? ctx->decode_us   : 0;

    return buildMetricsMap(
        env, prompt_len, decode_len, prefill_us, decode_us,
        finishReason(cbBuf, generated, WARM_UP_MAX_NEW_TOKENS)
    );
}

// Role-based generation. MNN applies the model's Jinja template to these
// messages; callers must not pre-format ChatML.
JNIEXPORT jobject JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_submitMessages(JNIEnv* env, jclass,
                                                           jlong sessionPtr,
                                                           jobjectArray jRoles,
                                                           jobjectArray jContents,
                                                           jobject progressListener) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (!llm) return buildMetricsMap(env, 0, 0, 0, 0);
    llm->reset();

    std::vector<std::pair<std::string, std::string>> messages;
    const jsize count = std::min(env->GetArrayLength(jRoles), env->GetArrayLength(jContents));
    messages.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(jRoles, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(jContents, i));
        const char* roleChars = env->GetStringUTFChars(role, nullptr);
        const char* contentChars = env->GetStringUTFChars(content, nullptr);
        messages.emplace_back(roleChars, contentChars);
        env->ReleaseStringUTFChars(role, roleChars);
        env->ReleaseStringUTFChars(content, contentChars);
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }

    jmethodID onProgress = nullptr;
    if (progressListener) {
        jclass listenerClass = env->GetObjectClass(progressListener);
        onProgress = env->GetMethodID(listenerClass, "onProgress", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(listenerClass);
    }
    KotlinCallbackBuf callback(env, progressListener, onProgress);
    std::ostream output(&callback);
    llm->response(messages, &output, "<eop>", 0);
    restoreAndroidSteppingStatusIfNeeded(llm);
    int generated = 0;
    const int maxNewTokens = configuredMaxNewTokens(llm);
    while (!callback.isStopped() && !callback.isEop() && generated < maxNewTokens) {
        llm->generate(1);
        ++generated;
        restoreAndroidSteppingStatusIfNeeded(llm);
    }
    callback.flushPending();
    if (progressListener && onProgress) {
        env->CallBooleanMethod(progressListener, onProgress, nullptr);
    }
    const LlmContext* ctx = llm->getContext();
    return buildMetricsMap(
        env,
        ctx ? ctx->prompt_len : 0,
        ctx ? ctx->gen_seq_len : 0,
        ctx ? ctx->prefill_us : 0,
        ctx ? ctx->decode_us : 0,
        finishReason(callback, generated, maxNewTokens)
    );
}

JNIEXPORT jobject JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_submitMessagesWithImage(
        JNIEnv* env, jclass, jlong sessionPtr, jobjectArray jRoles,
        jobjectArray jContents, jbyteArray jRgb, jint width, jint height,
        jobject progressListener) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (!llm || !jRgb || width <= 0 || height <= 0) {
        return buildMetricsMap(env, 0, 0, 0, 0);
    }
    const jsize expected = width * height * 3;
    if (env->GetArrayLength(jRgb) != expected) {
        LOGE("Invalid RGB image size");
        return buildMetricsMap(env, 0, 0, 0, 0);
    }
    llm->reset();
    std::vector<std::pair<std::string, std::string>> messages;
    const jsize count = std::min(env->GetArrayLength(jRoles), env->GetArrayLength(jContents));
    for (jsize i = 0; i < count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(jRoles, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(jContents, i));
        const char* roleChars = env->GetStringUTFChars(role, nullptr);
        const char* contentChars = env->GetStringUTFChars(content, nullptr);
        messages.emplace_back(roleChars, contentChars);
        env->ReleaseStringUTFChars(role, roleChars);
        env->ReleaseStringUTFChars(content, contentChars);
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }

    jbyte* rgb = env->GetByteArrayElements(jRgb, nullptr);
    MultimodalPrompt prompt;
    prompt.prompt_template = llm->apply_chat_template(messages);
    PromptImagePart image;
    image.width = width;
    image.height = height;
    image.image_data = MNN::Express::_Const(
        reinterpret_cast<uint8_t*>(rgb),
        {1, height, width, 3},
        MNN::Express::NHWC,
        halide_type_of<uint8_t>()
    );
    prompt.images["image_0"] = image;
    env->ReleaseByteArrayElements(jRgb, rgb, JNI_ABORT);

    jmethodID onProgress = nullptr;
    if (progressListener) {
        jclass listenerClass = env->GetObjectClass(progressListener);
        onProgress = env->GetMethodID(listenerClass, "onProgress", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(listenerClass);
    }
    KotlinCallbackBuf callback(env, progressListener, onProgress);
    std::ostream output(&callback);
    llm->response(prompt, &output, "<eop>", 0);
    restoreAndroidSteppingStatusIfNeeded(llm);
    int generated = 0;
    const int maxNewTokens = configuredMaxNewTokens(llm);
    while (!callback.isStopped() && !callback.isEop() && generated < maxNewTokens) {
        llm->generate(1);
        ++generated;
        restoreAndroidSteppingStatusIfNeeded(llm);
    }
    callback.flushPending();
    if (progressListener && onProgress) env->CallBooleanMethod(progressListener, onProgress, nullptr);
    prompt.images.clear(); // release the decoded tensor before returning to Kotlin
    const LlmContext* ctx = llm->getContext();
    return buildMetricsMap(
        env, ctx ? ctx->prompt_len : 0, ctx ? ctx->gen_seq_len : 0,
        ctx ? ctx->prefill_us : 0, ctx ? ctx->decode_us : 0,
        finishReason(callback, generated, maxNewTokens)
    );
}

// MnnNativeBridge.releaseSession(sessionPtr: Long)
JNIEXPORT void JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_releaseSession(JNIEnv* /*env*/, jclass /*cls*/,
                                                           jlong sessionPtr) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (llm) {
        LOGD("releaseSession: destroying ptr=%p", llm);
        Llm::destroy(llm);
    }
}

JNIEXPORT void JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_updateConfig(JNIEnv* env, jclass,
                                                         jlong sessionPtr,
                                                         jstring jConfig) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (!llm || !jConfig) return;
    const char* config = env->GetStringUTFChars(jConfig, nullptr);
    llm->set_config(std::string(config));
    env->ReleaseStringUTFChars(jConfig, config);
}

JNIEXPORT jstring JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_dumpConfig(JNIEnv* env, jclass,
                                                       jlong sessionPtr) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (!llm) return env->NewStringUTF("{}");
    const std::string config = llm->dump_config();
    return env->NewStringUTF(config.c_str());
}

JNIEXPORT void JNICALL
Java_com_edgetutor_mnn_llm_MnnNativeBridge_resetSession(JNIEnv*, jclass, jlong sessionPtr) {
    auto* llm = reinterpret_cast<Llm*>(sessionPtr);
    if (llm) llm->reset();
}

} // extern "C"
