package com.capablanca.chess.archive

import android.content.Context
import android.net.Uri
import androidx.core.content.FileProvider
import com.capablanca.chess.engine.NativeEngine
import com.capablanca.chess.engine.Variant
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

data class SavedGame(
    val id: String,
    val createdAtMs: Long,
    val variantId: String,
    val startFen: String = "",
    val whiteName: String,
    val blackName: String,
    val result: Int,
    val termText: String,
    val sourceTag: String,
    val movesInt: List<Int>,
    val movesUci: List<String>,
    val exported: Boolean = false
) {
    val resultPgn: String
        get() = when {
            result > 0 -> "1-0"
            result < 0 -> "0-1"
            else -> "1/2-1/2"
        }

    val dateLabel: String
        get() = SimpleDateFormat("dd.MM HH:mm", Locale.getDefault()).format(Date(createdAtMs))
}

class GameArchiveRepository(private val context: Context) {
    private val storeFile = File(context.filesDir, "mobile_archive.json")

    @Synchronized
    fun loadAll(): List<SavedGame> {
        if (!storeFile.exists()) return emptyList()
        return try {
            val root = JSONObject(storeFile.readText())
            val arr = root.optJSONArray("games") ?: return emptyList()
            val list = ArrayList<SavedGame>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val mi = o.optJSONArray("movesInt") ?: JSONArray()
                val mu = o.optJSONArray("movesUci") ?: JSONArray()
                val ints = ArrayList<Int>(mi.length())
                val ucis = ArrayList<String>(mu.length())
                for (j in 0 until mi.length()) ints.add(mi.getInt(j))
                for (j in 0 until mu.length()) ucis.add(mu.getString(j))
                list.add(
                    SavedGame(
                        id = o.optString("id", UUID.randomUUID().toString()),
                        createdAtMs = o.optLong("createdAtMs", System.currentTimeMillis()),
                        variantId = o.optString("variantId", Variant.CAPABLANCA.id),
                        startFen = o.optString("startFen", ""),
                        whiteName = o.optString("whiteName", "White"),
                        blackName = o.optString("blackName", "Black"),
                        result = o.optInt("result", 0),
                        termText = o.optString("termText", ""),
                        sourceTag = o.optString("sourceTag", "analysis"),
                        movesInt = ints,
                        movesUci = ucis,
                        exported = o.optBoolean("exported", false)
                    )
                )
            }
            list.sortedByDescending { it.createdAtMs }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    @Synchronized
    fun saveGame(game: SavedGame): List<SavedGame> {
        val current = loadAll().toMutableList()
        val idx = current.indexOfFirst { it.id == game.id }
        if (idx >= 0) current[idx] = game else current.add(0, game)
        writeAll(current)
        return current
    }

    @Synchronized
    fun deleteGame(id: String): List<SavedGame> {
        val next = loadAll().filterNot { it.id == id }
        writeAll(next)
        return next
    }

    @Synchronized
    fun markExported(ids: Set<String>): List<SavedGame> {
        val next = loadAll().map { if (it.id in ids) it.copy(exported = true) else it }
        writeAll(next)
        return next
    }

    private fun writeAll(games: List<SavedGame>) {
        val arr = JSONArray()
        for (g in games) {
            val o = JSONObject().apply {
                put("id", g.id)
                put("createdAtMs", g.createdAtMs)
                put("variantId", g.variantId)
                put("startFen", g.startFen)
                put("whiteName", g.whiteName)
                put("blackName", g.blackName)
                put("result", g.result)
                put("termText", g.termText)
                put("sourceTag", g.sourceTag)
                put("exported", g.exported)
                put("movesInt", JSONArray(g.movesInt))
                put("movesUci", JSONArray(g.movesUci))
            }
            arr.put(o)
        }
        val root = JSONObject().put("games", arr)
        val tmp = File(context.filesDir, "mobile_archive.json.tmp")
        tmp.writeText(root.toString())
        if (storeFile.exists()) storeFile.delete()
        tmp.renameTo(storeFile)
    }

    fun buildPgnText(games: List<SavedGame>): String {
        val sb = StringBuilder()
        val fmt = SimpleDateFormat("yyyy.MM.dd", Locale.US)
        for (g in games) {
            val ucis = if (g.movesUci.size == g.movesInt.size) {
                g.movesUci
            } else {
                g.movesInt.map { NativeEngine.moveUci(it) }
            }
            if (ucis.isEmpty()) continue
            val varName = if (g.variantId == Variant.GOTHIC.id) "Gothic" else "Capablanca"
            sb.appendLine("""[Event "Capablanca Mobile (${g.sourceTag})"]""")
            sb.appendLine("""[Site "Android"]""")
            sb.appendLine("""[Date "${fmt.format(Date(g.createdAtMs))}"]""")
            sb.appendLine("""[Variant "$varName"]""")
            sb.appendLine("""[White "${g.whiteName.replace("\"", "'")}"]""")
            sb.appendLine("""[Black "${g.blackName.replace("\"", "'")}"]""")
            sb.appendLine("""[Result "${g.resultPgn}"]""")
            if (g.startFen.isNotBlank() && g.startFen != Variant.GOTHIC.startFen) {
                sb.appendLine("""[SetUp "1"]""")
                sb.appendLine("""[FEN "${g.startFen}"]""")
            }
            if (g.termText.isNotBlank()) {
                sb.appendLine("""[Termination "${g.termText.replace("\"", "'")}"]""")
            }
            sb.appendLine()
            var col = 0
            for (i in ucis.indices) {
                val tok = if (i % 2 == 0) "${i / 2 + 1}. ${ucis[i]}" else ucis[i]
                if (col + tok.length + 1 > 80) {
                    sb.appendLine()
                    col = 0
                } else if (col > 0) {
                    sb.append(' ')
                    col++
                }
                sb.append(tok)
                col += tok.length
            }
            if (col > 0) sb.append(' ')
            sb.appendLine(g.resultPgn)
            sb.appendLine()
        }
        return sb.toString()
    }

    fun writeExportFile(games: List<SavedGame>, variantFilter: String? = null): Pair<File, Uri> {
        val filtered = if (variantFilter == null) games else games.filter { it.variantId == variantFilter }
        val exportsDir = File(context.filesDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val suffix = variantFilter ?: "all"
        val file = File(exportsDir, "capablanca_mobile_${suffix}_$stamp.pgn")
        file.writeText(buildPgnText(filtered))
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        return file to uri
    }
}
