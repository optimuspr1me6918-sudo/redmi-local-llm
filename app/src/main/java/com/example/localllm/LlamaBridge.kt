package com.example.localllm

/**
 * JNI bridge to llama.cpp (CPU only, n_gpu_layers = 0).
 * All calls are blocking: use them from a background thread.
 */
object LlamaBridge {

    init {
        System.loadLibrary("native-lib")
    }

    fun initModel(modelPath: String, nCtx: Int = 512, nThreads: Int = 4): Boolean =
        nativeInit(modelPath, nCtx, nThreads)

    fun generate(prompt: String, maxTokens: Int = 128, useChatML: Boolean = true): String =
        nativeGenerate(prompt, maxTokens, useChatML)

    /** Ask the running generation to stop at the next token. Does not block. */
    fun requestStop() = nativeRequestStop()

    /** Stats of the last generation: tokens, time and tok/s. */
    fun lastStats(): String = nativeLastStats()

    fun releaseModel() = nativeRelease()

    @JvmStatic
    private external fun nativeInit(modelPath: String, nCtx: Int, nThreads: Int): Boolean

    @JvmStatic
    private external fun nativeGenerate(prompt: String, maxTokens: Int, useChatML: Boolean): String

    @JvmStatic
    private external fun nativeLastStats(): String

    @JvmStatic
    private external fun nativeRequestStop()

    @JvmStatic
    private external fun nativeRelease()
}
