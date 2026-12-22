package com.example.localllm

import android.app.Activity
import android.app.AlertDialog
import android.os.Bundle
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File

class MainActivity : Activity() {

    private lateinit var modelPathInput: EditText
    private lateinit var promptInput: EditText
    private lateinit var runButton: Button
    private lateinit var outputView: TextView

    private var loadedPath: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        val header = TextView(this).apply {
            text = "LocalLLM — llama.cpp, CPU only (armeabi-v7a)\n" + stringFromJNI()
            textSize = 16f
        }
        root.addView(header)

        val modelLabel = TextView(this).apply { text = "Путь к .gguf файлу:" }
        root.addView(modelLabel)

        val defaultModel = File(getExternalFilesDir(null), "model.gguf").absolutePath
        modelPathInput = EditText(this).apply {
            hint = "…/model.gguf"
            setText(defaultModel)
        }
        root.addView(modelPathInput, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        val pickButton = Button(this).apply {
            text = "Выбрать .gguf из папки приложения"
            setOnClickListener { pickModelFile() }
        }
        root.addView(pickButton)

        val promptLabel = TextView(this).apply { text = "Промпт:" }
        root.addView(promptLabel)

        promptInput = EditText(this).apply {
            hint = "Введите промпт"
            setText("Hello my name is")
        }
        root.addView(promptInput, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        runButton = Button(this).apply {
            text = "Запустить"
            setOnClickListener { runGeneration() }
        }
        root.addView(runButton)

        outputView = TextView(this).apply {
            text = "Ответ появится здесь."
            textSize = 16f
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(this).apply {
            addView(outputView)
        }
        root.addView(scroll, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        setContentView(root)
    }

    private fun pickModelFile() {
        val dirs = listOfNotNull(getExternalFilesDir(null), filesDir)
        val files = dirs.flatMap { dir ->
            dir.listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) }
                ?.toList() ?: emptyList()
        }
        if (files.isEmpty()) {
            Toast.makeText(this, "В папке приложения нет .gguf файлов", Toast.LENGTH_LONG).show()
            return
        }
        val names = files.map { it.absolutePath }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Выберите модель")
            .setItems(names) { _, which -> modelPathInput.setText(names[which]) }
            .setNegativeButton("Отмена", null)
            .show()
    }

    private fun runGeneration() {
        val path = modelPathInput.text.toString().trim()
        val prompt = promptInput.text.toString()
        if (path.isEmpty()) {
            Toast.makeText(this, "Укажите путь к .gguf файлу", Toast.LENGTH_SHORT).show()
            return
        }

        runButton.isEnabled = false
        outputView.text = "Загрузка модели…"

        Thread {
            var result: String
            try {
                if (loadedPath != path) {
                    if (loadedPath != null) {
                        LlamaBridge.releaseModel()
                        loadedPath = null
                    }
                    val ok = LlamaBridge.initModel(path, 512, 4)
                    if (!ok) {
                        result = "ERROR: не удалось загрузить модель:\n$path"
                        runOnUiThread {
                            outputView.text = result
                            runButton.isEnabled = true
                        }
                        return@Thread
                    }
                    loadedPath = path
                }
                runOnUiThread { outputView.text = "Генерация…" }
                result = LlamaBridge.generate(prompt, 128)
            } catch (t: Throwable) {
                result = "ERROR: ${t.javaClass.simpleName}: ${t.message}"
            }
            runOnUiThread {
                outputView.text = result
                runButton.isEnabled = true
            }
        }.start()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (isFinishing) {
            loadedPath = null
            Thread { LlamaBridge.releaseModel() }.start()
        }
    }

    private external fun stringFromJNI(): String

    companion object {
        init {
            System.loadLibrary("native-lib")
        }
    }
}
