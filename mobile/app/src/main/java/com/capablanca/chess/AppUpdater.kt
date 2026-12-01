package com.capablanca.chess

import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

object AppUpdater {
    private const val API_LATEST = "https://api.github.com/repos/VLOD-ZDOV/CappyChess0/releases/latest"

    suspend fun downloadAndInstallLatestApk(
        context: Context,
        onStatus: (String) -> Unit,
    ) = withContext(Dispatchers.IO) {
        try {
            onStatus("Проверяю последний релиз…")
            val jsonText = httpGetText(API_LATEST)
            val root = JSONObject(jsonText)
            val tag = root.optString("tag_name", "")
            val assets = root.optJSONArray("assets") ?: run {
                onStatus("В релизе $tag нет файлов")
                return@withContext
            }
            var apkUrl: String? = null
            var apkName = "capablanca-update.apk"
            var sumsUrl: String? = null
            for (i in 0 until assets.length()) {
                val a = assets.getJSONObject(i)
                val name = a.optString("name")
                val url = a.optString("browser_download_url")
                if (name.endsWith(".apk", ignoreCase = true) && apkUrl == null) {
                    apkUrl = url
                    apkName = name
                } else if (name.startsWith("SHA256SUMS", ignoreCase = true)) {
                    sumsUrl = url
                }
            }
            if (apkUrl == null) {
                onStatus("В релизе $tag нет .apk")
                return@withContext
            }

            val expectedSha = sumsUrl?.let { url ->
                runCatching { parseSha256(httpGetText(url), apkName) }.getOrNull()
            }

            val outFile = File(context.cacheDir, "capablanca-update.apk")
            val tmpFile = File(context.cacheDir, "capablanca-update.apk.part")
            downloadFile(apkUrl, tmpFile) { got, total ->
                if (total > 0) {
                    val mbGot = got / (1024f * 1024f)
                    val mbTot = total / (1024f * 1024f)
                    onStatus(String.format("Скачиваю %s: %.1f / %.1f МБ", apkName, mbGot, mbTot))
                }
            }

            if (expectedSha != null && sha256(tmpFile) != expectedSha) {
                tmpFile.delete()
                onStatus("Ошибка контрольной суммы APK")
                return@withContext
            }

            if (outFile.exists()) outFile.delete()
            if (!tmpFile.renameTo(outFile)) {
                onStatus("Не удалось сохранить APK")
                return@withContext
            }

            onStatus("Запускаю установку ($tag)…")
            withContext(Dispatchers.Main) {
                val uri = FileProvider.getUriForFile(
                    context,
                    "${context.packageName}.fileprovider",
                    outFile,
                )
                val intent = Intent(Intent.ACTION_VIEW).apply {
                    setDataAndType(uri, "application/vnd.android.package-archive")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                context.startActivity(intent)
            }
        } catch (e: Exception) {
            onStatus("Ошибка обновления: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private fun httpGetText(url: String): String {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 20_000
            setRequestProperty("User-Agent", "CapablancaChessAndroid/1.0")
            setRequestProperty("Accept", "application/vnd.github+json")
        }
        return conn.inputStream.bufferedReader().use { it.readText() }
    }

    private fun downloadFile(url: String, dest: File, onProgress: (Long, Long) -> Unit) {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 60_000
            setRequestProperty("User-Agent", "CapablancaChessAndroid/1.0")
        }
        val total = conn.contentLengthLong
        var got = 0L
        var lastReport = 0L
        conn.inputStream.use { inp ->
            dest.outputStream().use { out ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = inp.read(buf)
                    if (n <= 0) break
                    out.write(buf, 0, n)
                    got += n
                    val now = System.currentTimeMillis()
                    if (now - lastReport > 250) {
                        lastReport = now
                        onProgress(got, total)
                    }
                }
            }
        }
    }

    private fun parseSha256(sumsText: String, fileName: String): String? {
        val re = Regex("([0-9a-fA-F]{64})\\s+\\*?(\\S+)")
        for (m in re.findAll(sumsText)) {
            if (m.groupValues[2] == fileName) return m.groupValues[1].lowercase()
        }
        return null
    }

    private fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { inp ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = inp.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
