#include <jni.h>
#include <android/log.h>

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#define LOG_TAG "LocalLLM"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::mutex g_mutex;
llama_model *   g_model = nullptr;
llama_context * g_ctx   = nullptr;
bool            g_backend_initialized = false;

void release_locked() {
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

std::string jstring_to_std(JNIEnv * env, jstring s) {
    if (s == nullptr) {
        return std::string();
    }
    const char * chars = env->GetStringUTFChars(s, nullptr);
    if (chars == nullptr) {
        return std::string();
    }
    std::string result(chars);
    env->ReleaseStringUTFChars(s, chars);
    return result;
}

// Fill a batch with tokens at consecutive positions starting at pos_0.
// Output logits are requested only for the last token in the batch.
void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_localllm_MainActivity_stringFromJNI(
        JNIEnv * env,
        jobject /* this */) {
    std::string hello = "Hello from JNI (armeabi-v7a, CPU only)";
    return env->NewStringUTF(hello.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_localllm_LlamaBridge_nativeInit(
        JNIEnv * env,
        jobject /* this */,
        jstring modelPath,
        jint nCtx,
        jint nThreads) {
    std::lock_guard<std::mutex> lock(g_mutex);

    release_locked();

    const std::string path = jstring_to_std(env, modelPath);
    if (path.empty()) {
        LOGE("initModel: empty model path");
        return JNI_FALSE;
    }

    if (!g_backend_initialized) {
        llama_backend_init();
        g_backend_initialized = true;
    }

    llama_model_params model_params = llama_model_default_params();
    // CPU only: never offload layers to a GPU.
    model_params.n_gpu_layers = 0;
    model_params.devices = nullptr;

    g_model = llama_model_load_from_file(path.c_str(), model_params);
    if (g_model == nullptr) {
        LOGE("initModel: failed to load model: %s", path.c_str());
        return JNI_FALSE;
    }

    const uint32_t ctx_size = nCtx > 0 ? static_cast<uint32_t>(nCtx) : 512u;
    const int32_t threads = nThreads > 0 ? static_cast<int32_t>(nThreads) : 4;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = ctx_size;
    ctx_params.n_batch = ctx_size;
    ctx_params.n_threads = threads;
    ctx_params.n_threads_batch = threads;
    ctx_params.no_perf = true;

    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (g_ctx == nullptr) {
        LOGE("initModel: failed to create context");
        llama_model_free(g_model);
        g_model = nullptr;
        return JNI_FALSE;
    }

    LOGI("initModel: loaded %s (n_ctx=%u, n_threads=%d, n_gpu_layers=0)", path.c_str(), ctx_size, threads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_localllm_LlamaBridge_nativeGenerate(
        JNIEnv * env,
        jobject /* this */,
        jstring prompt,
        jint maxTokens) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto error_string = [env](const std::string & msg) -> jstring {
        return env->NewStringUTF(msg.c_str());
    };

    if (g_model == nullptr || g_ctx == nullptr) {
        return error_string("ERROR: model is not loaded");
    }

    const std::string prompt_str = jstring_to_std(env, prompt);
    if (prompt_str.empty()) {
        return error_string("ERROR: empty prompt");
    }

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    if (vocab == nullptr) {
        return error_string("ERROR: no vocab");
    }

    int32_t n_prompt = -llama_tokenize(vocab, prompt_str.c_str(), static_cast<int32_t>(prompt_str.size()),
                                       nullptr, 0, true, true);
    if (n_prompt <= 0) {
        return error_string("ERROR: tokenize failed");
    }

    std::vector<llama_token> tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(vocab, prompt_str.c_str(), static_cast<int32_t>(prompt_str.size()),
                       tokens.data(), n_prompt, true, true) < 0) {
        return error_string("ERROR: tokenize failed");
    }

    const uint32_t n_ctx = llama_n_ctx(g_ctx);
    const int32_t n_predict = maxTokens > 0 ? static_cast<int32_t>(maxTokens) : 128;

    // Truncate the prompt from the left so that generation fits into the context.
    const size_t max_prompt_tokens =
            n_ctx > static_cast<uint32_t>(n_predict) + 1 ? static_cast<size_t>(n_ctx - n_predict - 1) : 1;
    if (tokens.size() > max_prompt_tokens) {
        tokens.erase(tokens.begin(), tokens.end() - static_cast<std::ptrdiff_t>(max_prompt_tokens));
    }

    // Start every generation from a clean KV cache.
    llama_memory_clear(llama_get_memory(g_ctx), true);

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch_ext * batch = llama_batch_ext_init(g_ctx);
    if (batch == nullptr) {
        llama_sampler_free(smpl);
        return error_string("ERROR: batch init failed");
    }

    std::string output;

    // Evaluate the prompt.
    batch_set_tokens(batch, tokens.data(), static_cast<int32_t>(tokens.size()), 0);
    if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        llama_batch_ext_free(batch);
        llama_sampler_free(smpl);
        return error_string("ERROR: prompt decode failed");
    }

    int32_t n_pos = static_cast<int32_t>(tokens.size());
    int32_t n_generated = 0;

    while (n_generated < n_predict && n_pos < static_cast<int32_t>(n_ctx)) {
        const llama_token id = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }

        char buf[256];
        int32_t n_piece = llama_token_to_piece(vocab, id, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
        if (n_piece < 0) {
            std::vector<char> big(static_cast<size_t>(-n_piece));
            n_piece = llama_token_to_piece(vocab, id, big.data(), static_cast<int32_t>(big.size()), 0, true);
            if (n_piece > 0) {
                output.append(big.data(), static_cast<size_t>(n_piece));
            }
        } else if (n_piece > 0) {
            output.append(buf, static_cast<size_t>(n_piece));
        }

        batch_set_tokens(batch, &id, 1, n_pos);
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("generate: decode failed at position %d", n_pos);
            break;
        }
        ++n_pos;
        ++n_generated;
    }

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);

    LOGI("generate: %d tokens produced", n_generated);
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_localllm_LlamaBridge_nativeRelease(
        JNIEnv * /* env */,
        jobject /* this */) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
    LOGI("releaseModel: released");
}
