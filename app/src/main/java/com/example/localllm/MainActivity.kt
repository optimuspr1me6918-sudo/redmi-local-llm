package com.example.localllm

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.ViewGroup
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File

class MainActivity : Activity() {

    private lateinit var modelPathInput: EditText
    private lateinit var promptInput: EditText
    private lateinit var runButton: Button
    private lateinit var stopButton: Button
    private lateinit var chatMlCheck: CheckBox
    private lateinit var importButton: Button
    private lateinit var outputView: TextView
    private lateinit var statsView: TextView
    private lateinit var copyProgress: ProgressBar
    private lateinit var copyStatus: TextView

    private var loadedPath: String? = null
    private var copying = false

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

        val defaultModel = File(modelDir(), "model.gguf").absolutePath
        modelPathInput = EditText(this).apply {
            hint = "…/model.gguf"
            setText(defaultModel)
        }
        root.addView(modelPathInput, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        importButton = Button(this).apply {
            text = "Импорт .gguf"
            setOnClickListener { importGguf() }
        }
        root.addView(importButton)

        copyProgress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            visibility = ProgressBar.GONE
        }
        root.addView(copyProgress, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        copyStatus = TextView(this).apply { text = "" }
        root.addView(copyStatus)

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

        chatMlCheck = CheckBox(this).apply {
            text = "ChatML (Qwen2.5)"
            isChecked = true
        }
        root.addView(chatMlCheck)

        runButton = Button(this).apply {
            text = "Запустить"
            setOnClickListener { runGeneration() }
        }
        root.addView(runButton)

        stopButton = Button(this).apply {
            text = "Стоп"
            isEnabled = false
            setOnClickListener { requestStop() }
        }
        root.addView(stopButton)

        statsView = TextView(this).apply {
            text = ""
            textSize = 13f
        }
        root.addView(statsView)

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

    private fun modelDir(): File {
        val dir = getExternalFilesDir(null) ?: filesDir
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    private fun importGguf() {
        if (copying) {
            Toast.makeText(this, "Копирование уже идёт", Toast.LENGTH_SHORT).show()
            return
        }
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("application/octet-stream", "*/*"))
        }
        @Suppress("DEPRECATION")
        startActivityForResult(intent, REQ_OPEN_GGUF)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_OPEN_GGUF && resultCode == RESULT_OK) {
            val uri = data?.data
            if (uri == null) {
                Toast.makeText(this, "Файл не выбран", Toast.LENGTH_SHORT).show()
                return
            }
            copyGgufFromUri(uri)
        }
    }

    private fun copyGgufFromUri(uri: Uri) {
        var displayName: String? = null
        var declaredSize = -1L
        try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
                ?.use { c ->
                    if (c.moveToFirst()) {
                        val nameIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        val sizeIdx = c.getColumnIndex(OpenableColumns.SIZE)
                        if (nameIdx >= 0 && !c.isNull(nameIdx)) displayName = c.getString(nameIdx)
                        if (sizeIdx >= 0 && !c.isNull(sizeIdx)) declaredSize = c.getLong(sizeIdx)
                    }
                }
        } catch (_: Throwable) {
        }

        val safeName = (displayName ?: "model.gguf")
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .ifBlank { "model.gguf" }
        val dir = modelDir()
        val dest = File(dir, safeName)

        copying = true
        importButton.isEnabled = false
        runButton.isEnabled = false
        copyProgress.visibility = ProgressBar.VISIBLE
        copyProgress.progress = 0
        copyStatus.text = "Копирование: 0.0 МБ" + if (declaredSize > 0) " / ${mb(declaredSize)} МБ" else ""

        Thread {
            var error: String? = null
            var copied = 0L
            try {
                val input = contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Не удалось открыть файл")
                input.use { ins ->
                    dest.outputStream().use { outs ->
                        val buf = ByteArray(256 * 1024)
                        var lastShown = 0L
                        while (true) {
                            val n = ins.read(buf)
                            if (n <= 0) break
                            outs.write(buf, 0, n)
                            copied += n
                            if (copied - lastShown >= 512 * 1024) {
                                lastShown = copied
                                val pct = if (declaredSize > 0) ((copied * 100) / declaredSize).toInt() else 0
                                val cur = copied
                                runOnUiThread {
                                    copyProgress.progress = pct.coerceIn(0, 100)
                                    copyStatus.text = "Копирование: ${mb(cur)} МБ" +
                                        if (declaredSize > 0) " / ${mb(declaredSize)} МБ ($pct%)" else ""
                                }
                            }
                        }
                        outs.flush()
                    }
                }
            } catch (t: Throwable) {
                error = "${t.javaClass.simpleName}: ${t.message}"
            }

            val finalSize = if (error == null) dest.length() else 0L
            runOnUiThread {
                copying = false
                importButton.isEnabled = true
                runButton.isEnabled = true
                copyProgress.visibility = ProgressBar.GONE
                if (error != null) {
                    copyStatus.text = "Ошибка копирования: $error"
                    Toast.makeText(this, "Ошибка копирования: $error", Toast.LENGTH_LONG).show()
                } else if (finalSize <= 0L) {
                    dest.delete()
                    copyStatus.text = "Ошибка: скопированный файл пуст"
                    Toast.makeText(this, "Ошибка: скопированный файл пуст", Toast.LENGTH_LONG).show()
                } else {
                    copyStatus.text = "Готово: ${dest.name} (${mb(finalSize)} МБ)"
                    modelPathInput.setText(dest.absolutePath)
                    Toast.makeText(this, "Файл импортирован: ${dest.name} (${mb(finalSize)} МБ)", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    private fun mb(bytes: Long): String = String.format("%.1f", bytes / (1024.0 * 1024.0))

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
        if (copying) {
            Toast.makeText(this, "Подождите, файл ещё копируется", Toast.LENGTH_SHORT).show()
            return
        }
        val path = modelPathInput.text.toString().trim()
        val prompt = promptInput.text.toString()
        if (path.isEmpty()) {
            Toast.makeText(this, "Укажите путь к .gguf файлу", Toast.LENGTH_SHORT).show()
            return
        }

        val useChatML = chatMlCheck.isChecked
        runButton.isEnabled = false
        stopButton.isEnabled = true
        statsView.text = ""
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
                            stopButton.isEnabled = false
                        }
                        return@Thread
                    }
                    loadedPath = path
                }
                runOnUiThread { outputView.text = "Генерация…" }
                result = LlamaBridge.generate(prompt, 128, useChatML)
            } catch (t: Throwable) {
                result = "ERROR: ${t.javaClass.simpleName}: ${t.message}"
            }
            val stats = try {
                LlamaBridge.lastStats()
            } catch (_: Throwable) {
                ""
            }
            runOnUiThread {
                outputView.text = result
                statsView.text = stats
                runButton.isEnabled = true
                stopButton.isEnabled = false
            }
        }.start()
    }

    private fun requestStop() {
        stopButton.isEnabled = false
        Toast.makeText(this, "Останавливаю генерацию…", Toast.LENGTH_SHORT).show()
        Thread { LlamaBridge.requestStop() }.start()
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
        private const val REQ_OPEN_GGUF = 1001

        init {
            System.loadLibrary("native-lib")
        }
    }
}
