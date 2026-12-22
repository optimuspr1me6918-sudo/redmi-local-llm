#include <jni.h>
#include <android/log.h>

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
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

// Stop request from the UI thread. Does not take g_mutex.
std::atomic<bool> g_stop_requested{false};

// Stats of the last generation, protected by its own mutex.
std::mutex  g_stats_mutex;
std::string g_last_stats = "нет данных";

// Qwen2.5 special token ids.
constexpr llama_token QWEN_EOS_IM_END     = 151645; // <|im_end|>
constexpr llama_token QWEN_EOS_END_OF_TEXT = 151643; // <|endoftext|>

const char * CHATML_IM_START   = "<|im_start|>";
const char * CHATML_IM_END     = "<|im_end|>";
const char * CHATML_END_OF_TEXT = "<|endoftext|>";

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

// Wrap a user prompt into the Qwen2.5 ChatML template.
// A prompt that already contains <|im_start|> is left unchanged.
std::string apply_chatml(const std::string & user_prompt) {
    if (user_prompt.find(CHATML_IM_START) != std::string::npos) {
        return user_prompt;
    }
    std::string out;
    out.reserve(user_prompt.size() + 128);
    out += CHATML_IM_START;
    out += "system\nYou are a helpful assistant.";
    out += CHATML_IM_END;
    out += "\n";
    out += CHATML_IM_START;
    out += "user\n";
    out += user_prompt;
    out += CHATML_IM_END;
    out += "\n";
    out += CHATML_IM_START;
    out += "assistant\n";
    return out;
}

// Cut a trailing special marker from the answer.
void strip_tail(std::string & text, const char * marker) {
    const size_t pos = text.find(marker);
    if (pos != std::string::npos) {
        text.erase(pos);
    }
}

void set_stats(const std::string & s) {
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    g_last_stats = s;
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
        jint maxTokens,
        jboolean useChatML) {
    std::lock_guard<std::mutex> lock(g_mutex);

    auto error_string = [env](const std::string & msg) -> jstring {
        return env->NewStringUTF(msg.c_str());
    };

    if (g_model == nullptr || g_ctx == nullptr) {
        return error_string("ERROR: model is not loaded");
    }

    const std::string raw_prompt = jstring_to_std(env, prompt);
    if (raw_prompt.empty()) {
        return error_string("ERROR: empty prompt");
    }

    const std::string prompt_str = useChatML ? apply_chatml(raw_prompt) : raw_prompt;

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

    // Start every generation from a clean KV cache and a cleared stop flag.
    llama_memory_clear(llama_get_memory(g_ctx), true);
    g_stop_requested.store(false);

    // Sampling parameters from Qwen2.5 generation_config.json:
    // temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.1.
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.8f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch_ext * batch = llama_batch_ext_init(g_ctx);
    if (batch == nullptr) {
        llama_sampler_free(smpl);
        return error_string("ERROR: batch init failed");
    }

    std::string output;

    const auto t_start = std::chrono::steady_clock::now();

    // Evaluate the prompt.
    batch_set_tokens(batch, tokens.data(), static_cast<int32_t>(tokens.size()), 0);
    if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        llama_batch_ext_free(batch);
        llama_sampler_free(smpl);
        return error_string("ERROR: prompt decode failed");
    }

    int32_t n_pos = static_cast<int32_t>(tokens.size());
    int32_t n_generated = 0;
    bool stopped_by_user = false;

    while (n_generated < n_predict && n_pos < static_cast<int32_t>(n_ctx)) {
        if (g_stop_requested.load()) {
            stopped_by_user = true;
            break;
        }

        const llama_token id = llama_sampler_sample(smpl, g_ctx, -1);
        if (id == QWEN_EOS_IM_END || id == QWEN_EOS_END_OF_TEXT || llama_vocab_is_eog(vocab, id)) {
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

        ++n_generated;

        // Cut the answer as soon as an end marker appears as text.
        if (output.find(CHATML_IM_END) != std::string::npos) {
            strip_tail(output, CHATML_IM_END);
            break;
        }
        if (output.find(CHATML_END_OF_TEXT) != std::string::npos) {
            strip_tail(output, CHATML_END_OF_TEXT);
            break;
        }

        batch_set_tokens(batch, &id, 1, n_pos);
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("generate: decode failed at position %d", n_pos);
            break;
        }
        ++n_pos;
    }

    strip_tail(output, CHATML_IM_END);
    strip_tail(output, CHATML_END_OF_TEXT);

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);

    const auto t_end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t_end - t_start).count();
    const double tps = seconds > 0.0 ? static_cast<double>(n_generated) / seconds : 0.0;

    char stats[128];
    std::snprintf(stats, sizeof(stats), "%d ток. за %.2f с, %.1f ток/с", n_generated, seconds, tps);
    set_stats(stats);

    LOGI("generate: %d tokens in %.2f s (%.1f tok/s), stopped_by_user=%d, chatml=%d",
         n_generated, seconds, tps, stopped_by_user ? 1 : 0, useChatML ? 1 : 0);
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_localllm_LlamaBridge_nativeLastStats(
        JNIEnv * env,
        jobject /* this */) {
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    return env->NewStringUTF(g_last_stats.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_localllm_LlamaBridge_nativeRequestStop(
        JNIEnv * /* env */,
        jobject /* this */) {
    g_stop_requested.store(true);
    LOGI("requestStop: stop flag set");
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_localllm_LlamaBridge_nativeRelease(
        JNIEnv * /* env */,
        jobject /* this */) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
    LOGI("releaseModel: released");
}
