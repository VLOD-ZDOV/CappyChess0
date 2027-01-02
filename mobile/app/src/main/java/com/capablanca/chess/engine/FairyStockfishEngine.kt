package com.capablanca.chess.engine

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.abs
import kotlin.math.exp

data class FsfOptions(
    val threads: Int = 2,
    val hashMb: Int = 64,
    val multipv: Int = 4,
    val skillLevel: Int = 20,
    val limitStrength: Boolean = false,
    val uciElo: Int = 2000
)

class FairyStockfishEngine(
    private val context: Context,
    private val scope: CoroutineScope
) {
    private val ioMutex = Mutex()
    private var process: Process? = null
    private var writer: BufferedWriter? = null
    private var reader: BufferedReader? = null

    @Volatile
    private var activeJob: Job? = null

    @Volatile
    private var stopRequested = false

    @Volatile
    var nnueActive: Boolean = false
        private set

    @Volatile
    var engineName: String = "Fairy-Stockfish 14 LB"
        private set

    private var lastVariantIsGothic: Boolean? = null
    private var lastThreads = -1
    private var lastHash = -1
    private var lastNnuePath: String? = null
    private var lastMultiPv = -1
    private var lastStrengthApplied = false

    fun binaryFile(): File = File(context.applicationInfo.nativeLibraryDir, "libfairy_stockfish.so")

    fun binaryAvailable(): Boolean {
        val f = binaryFile()
        return f.exists() && f.canExecute()
    }

    fun nnueDir(): File = File(context.filesDir, "fsf").apply { mkdirs() }

    fun nnueFile(): File = File(nnueDir(), NNUE_FILENAME)

    fun activeNnueFile(): File? {
        val def = nnueFile()
        if (def.exists() && def.length() > MIN_NNUE_BYTES) return def
        return nnueDir().listFiles()?.firstOrNull {
            it.isFile && it.name.endsWith(".nnue", ignoreCase = true) && it.length() > MIN_NNUE_BYTES
        }
    }

    fun hasNnue(): Boolean = activeNnueFile() != null

    fun deleteNnue(): Boolean {
        stop()
        val f = activeNnueFile()
        val ok = f?.delete() ?: true
        lastNnuePath = null
        nnueActive = false
        return ok
    }

    suspend fun downloadNnue(onProgress: (String) -> Unit): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            val dir = nnueDir()
            val dst = File(dir, NNUE_FILENAME)
            if (dst.exists() && dst.length() > MIN_NNUE_BYTES) {
                onProgress("NNUE уже скачана (${dst.length() / 1048576} МБ)")
                return@runCatching dst
            }
            val part = File(dir, "$NNUE_FILENAME.part")
            onProgress("Подключаюсь к серверу NNUE…")
            var currentUrl = NNUE_DOWNLOAD_URL
            var conn: HttpURLConnection? = null
            var redirects = 0
            while (redirects < 6) {
                val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = 20_000
                    readTimeout = 45_000
                    setRequestProperty("User-Agent", "CapablancaAndroid/1.0")
                }
                val code = c.responseCode
                if (code in 300..399) {
                    val loc = c.getHeaderField("Location")
                    c.disconnect()
                    if (loc.isNullOrBlank()) error("Пустой редирект ($code)")
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    redirects++
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    c.disconnect()
                    error("HTTP $code при скачивании NNUE")
                }
                conn = c
                break
            }
            val activeConn = conn ?: error("Слишком много редиректов при скачивании NNUE")
            try {
                val total = activeConn.contentLengthLong
                var got = 0L
                var lastReportMs = 0L
                activeConn.inputStream.use { inp ->
                    FileOutputStream(part).use { out ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val n = inp.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                            got += n
                            val now = SystemClock.elapsedRealtime()
                            if (now - lastReportMs >= 250L) {
                                lastReportMs = now
                                val msg = if (total > 0) {
                                    String.format(
                                        "Скачиваю NNUE: %.1f / %.1f МБ",
                                        got / 1048576.0,
                                        total / 1048576.0
                                    )
                                } else {
                                    String.format("Скачиваю NNUE: %.1f МБ", got / 1048576.0)
                                }
                                onProgress(msg)
                            }
                        }
                    }
                }
            } finally {
                activeConn.disconnect()
            }

            if (part.length() < MIN_NNUE_BYTES) {
                part.delete()
                error("Файл NNUE слишком мал или повреждён. Скачайте вручную с fairy-stockfish.github.io/nnue/")
            }
            val head = part.inputStream().use { inp ->
                val b = ByteArray(32)
                val r = inp.read(b)
                if (r > 0) String(b, 0, r).trim().lowercase() else ""
            }
            if (head.startsWith("<!doc") || head.startsWith("<html")) {
                part.delete()
                error("Сервер вернул HTML вместо файла NNUE")
            }

            if (dst.exists()) dst.delete()
            if (!part.renameTo(dst)) {
                part.copyTo(dst, overwrite = true)
                part.delete()
            }
            lastNnuePath = null
            onProgress("NNUE готова (${dst.length() / 1048576} МБ)")
            dst
        }
    }

    suspend fun importNnueFromUri(uri: Uri, onProgress: (String) -> Unit): Result<File> =
        withContext(Dispatchers.IO) {
            runCatching {
                onProgress("Копирую файл NNUE…")
                val dir = nnueDir()
                val dst = File(dir, NNUE_FILENAME)
                val part = File(dir, "$NNUE_FILENAME.part")
                context.contentResolver.openInputStream(uri)?.use { inp ->
                    FileOutputStream(part).use { out ->
                        inp.copyTo(out, 64 * 1024)
                    }
                } ?: error("Не удалось открыть выбранный файл")
                if (part.length() < MIN_NNUE_BYTES) {
                    part.delete()
                    error("Выбранный файл слишком мал для сети Capablanca NNUE")
                }
                if (dst.exists()) dst.delete()
                if (!part.renameTo(dst)) {
                    part.copyTo(dst, overwrite = true)
                    part.delete()
                }
                lastNnuePath = null
                onProgress("NNUE импортирована (${dst.length() / 1048576} МБ)")
                dst
            }
        }

    fun stop() {
        stopRequested = true
        try {
            writer?.apply {
                write("stop\n")
                flush()
            }
        } catch (_: Throwable) {
        }
        activeJob?.cancel()
        activeJob = null
    }

    fun shutdown() {
        stop()
        try {
            writer?.apply {
                write("quit\n")
                flush()
            }
        } catch (_: Throwable) {
        }
        try {
            process?.destroy()
        } catch (_: Throwable) {
        }
        process = null
        writer = null
        reader = null
        lastVariantIsGothic = null
        nnueActive = false
    }

    private fun ensureProcessLocked() {
        val p = process
        if (p != null && p.isAlive) return
        val bin = binaryFile()
        if (!bin.exists()) error("Бинарник Fairy-Stockfish не найден в APK")
        if (!bin.canExecute()) bin.setExecutable(true)

        val pb = ProcessBuilder(bin.absolutePath)
            .directory(context.filesDir)
            .redirectErrorStream(true)
        val started = pb.start()
        process = started
        writer = BufferedWriter(OutputStreamWriter(started.outputStream, Charsets.UTF_8))
        reader = BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8))

        lastVariantIsGothic = null
        lastThreads = -1
        lastHash = -1
        lastNnuePath = null
        lastMultiPv = -1
        lastStrengthApplied = false
        nnueActive = false

        sendLocked("uci")
        while (true) {
            val line = reader?.readLine() ?: error("Fairy-Stockfish завершился при запуске")
            if (line.startsWith("id name ")) {
                engineName = line.removePrefix("id name ").trim()
            } else if (line.trim() == "uciok") {
                break
            }
        }
        sendLocked("setoption name UCI_ShowWDL value true")
    }

    private fun sendLocked(cmd: String) {
        val w = writer ?: error("Fairy-Stockfish не запущен")
        w.write(cmd)
        w.write("\n")
        w.flush()
    }

    private fun configureLocked(
        isGothic: Boolean,
        opts: FsfOptions,
        multipv: Int,
        applyStrength: Boolean
    ) {
        val nnuePath = activeNnueFile()?.absolutePath ?: ""
        val needVariantOrNnue =
            lastVariantIsGothic != isGothic ||
                lastNnuePath != nnuePath ||
                lastThreads != opts.threads ||
                lastHash != opts.hashMb

        if (needVariantOrNnue) {
            sendLocked("setoption name Threads value ${opts.threads.coerceIn(1, 8)}")
            sendLocked("setoption name Hash value ${opts.hashMb.coerceIn(16, 256)}")
            sendLocked("setoption name UCI_ShowWDL value true")
            sendLocked("setoption name UCI_Variant value ${if (isGothic) "gothic" else "capablanca"}")
            nnueActive = false
            if (nnuePath.isNotEmpty()) {
                sendLocked("setoption name Use NNUE value true")
                sendLocked("setoption name EvalFile value $nnuePath")
            } else {
                sendLocked("setoption name Use NNUE value false")
            }
            lastVariantIsGothic = isGothic
            lastThreads = opts.threads
            lastHash = opts.hashMb
            lastNnuePath = nnuePath
            lastMultiPv = -1
            lastStrengthApplied = !applyStrength
        }

        val mpv = multipv.coerceIn(1, 8)
        if (lastMultiPv != mpv) {
            sendLocked("setoption name MultiPV value $mpv")
            lastMultiPv = mpv
        }

        if (applyStrength) {
            if (opts.limitStrength) {
                sendLocked("setoption name UCI_LimitStrength value true")
                sendLocked("setoption name UCI_Elo value ${opts.uciElo.coerceIn(500, 2850)}")
                sendLocked("setoption name Skill Level value 20")
            } else {
                sendLocked("setoption name UCI_LimitStrength value false")
                sendLocked("setoption name Skill Level value ${opts.skillLevel.coerceIn(-20, 20)}")
            }
            lastStrengthApplied = true
        } else if (lastStrengthApplied) {
            sendLocked("setoption name UCI_LimitStrength value false")
            sendLocked("setoption name Skill Level value 20")
            lastStrengthApplied = false
        }

        sendLocked("isready")
        while (true) {
            val line = reader?.readLine() ?: error("Fairy-Stockfish не ответил readyok")
            parseInfoString(line)
            if (line.trim() == "readyok") break
        }
    }

    private fun parseInfoString(line: String) {
        if (!line.startsWith("info string ")) return
        val msg = line.removePrefix("info string ")
        if (msg.contains("NNUE evaluation using", ignoreCase = true) &&
            msg.contains("enabled", ignoreCase = true)
        ) {
            nnueActive = true
        } else if (msg.contains("classical evaluation", ignoreCase = true)) {
            nnueActive = false
        }
    }

    fun startAnalysis(
        moves: IntArray,
        startFen: String,
        isGothic: Boolean,
        opts: FsfOptions,
        maxTimeMs: Long = 0L,
        onSnapshot: (SearchSnapshot) -> Unit,
        onError: (String) -> Unit = {}
    ) {
        stop()
        activeJob = scope.launch(Dispatchers.IO) {
            try {
                runSearchInternal(
                    moves = moves,
                    startFen = startFen,
                    isGothic = isGothic,
                    opts = opts,
                    multipv = opts.multipv,
                    maxTimeMs = maxTimeMs,
                    applyStrength = false,
                    onSnapshot = onSnapshot
                )
            } catch (_: CancellationException) {
            } catch (t: Throwable) {
                onError(t.message ?: "Ошибка Fairy-Stockfish")
            }
        }
    }

    suspend fun searchOnce(
        moves: IntArray,
        startFen: String,
        isGothic: Boolean,
        opts: FsfOptions,
        multipv: Int = 1,
        maxTimeMs: Long = 600L,
        applyStrength: Boolean = true,
        onProgress: (SearchSnapshot) -> Unit = {}
    ): SearchSnapshot = withContext(Dispatchers.IO) {
        var last = SearchSnapshot(isUci = true)
        runSearchInternal(
            moves = moves,
            startFen = startFen,
            isGothic = isGothic,
            opts = opts,
            multipv = multipv,
            maxTimeMs = maxTimeMs.coerceAtLeast(30L),
            applyStrength = applyStrength,
            onSnapshot = {
                last = it
                onProgress(it)
            }
        )
        last
    }

    suspend fun reviewFullGame(
        moves: IntArray,
        startFen: String,
        isGothic: Boolean,
        opts: FsfOptions,
        timeMsPerPly: Long,
        onProgress: (done: Int, total: Int, ply: Int, whitePct: Float) -> Unit
    ): Map<Int, PlyReview> = withContext(Dispatchers.IO) {
        val total = moves.size + 1
        val snapPerPly = ArrayList<SearchSnapshot>(total)

        for (ply in 0..moves.size) {
            currentCoroutineContext().ensureActive()
            val prefix = moves.copyOf(ply)
            val snap = searchOnce(
                moves = prefix,
                startFen = startFen,
                isGothic = isGothic,
                opts = opts,
                multipv = 2,
                maxTimeMs = timeMsPerPly.coerceAtLeast(60L),
                applyStrength = false
            )
            snapPerPly.add(snap)
            val whitePct = MctsController.snapshotWhitePct(snap)
            onProgress(ply + 1, total, ply, whitePct)
        }

        val initialSide = NativeEngine.positionState(IntArray(0), startFen).side
        val reviews = linkedMapOf<Int, PlyReview>()
        for (ply in 0 until moves.size) {
            val before = snapPerPly[ply]
            val after = snapPerPly[ply + 1]
            val stm = (initialSide + ply) % 2
            val playedUci = NativeEngine.moveUci(moves[ply])
            val bestStat = before.moves.firstOrNull()
            val bestUci = bestStat?.uci ?: playedUci
            val bestInt = bestStat?.move ?: moves[ply]
            val secondBestWin = before.moves.getOrNull(1)?.let {
                ((it.w + 0.5f * it.d) * 100f).coerceIn(0f, 100f)
            }

            val wBeforeStm = if (stm == 0) MctsController.snapshotWhitePct(before)
            else 100f - MctsController.snapshotWhitePct(before)
            val wAfterStm = if (stm == 0) MctsController.snapshotWhitePct(after)
            else 100f - MctsController.snapshotWhitePct(after)
            val drop = (wBeforeStm - wAfterStm).coerceAtLeast(0f)
            val acc = (103.1668 * exp(-0.04354 * drop.toDouble()) - 3.1669)
                .toFloat().coerceIn(0f, 100f)

            val isOnlyMove = playedUci == bestUci && secondBestWin != null && (wBeforeStm - secondBestWin) >= 10f
            val quality = when {
                isOnlyMove -> MoveQuality.GREAT
                playedUci == bestUci && drop < 1.5f -> MoveQuality.BEST
                drop < 2.5f -> MoveQuality.EXCELLENT
                drop < 5.5f -> MoveQuality.GOOD
                drop < 10.5f -> MoveQuality.INACCURACY
                drop < 20.0f -> MoveQuality.MISTAKE
                else -> MoveQuality.BLUNDER
            }
            val nag = when (quality) {
                MoveQuality.INACCURACY -> "?!"
                MoveQuality.MISTAKE -> "?"
                MoveQuality.BLUNDER -> "??"
                else -> ""
            }
            reviews[ply + 1] = PlyReview(
                ply = ply + 1,
                sideToMove = stm,
                whiteWinPct = MctsController.snapshotWhitePct(after),
                bestMoveUci = bestUci,
                bestMoveInt = bestInt,
                bestWinPct = wBeforeStm,
                playedWinPct = wAfterStm,
                winDropPct = drop,
                accuracy = acc,
                quality = quality,
                nag = nag
            )
        }
        reviews
    }

    private suspend fun runSearchInternal(
        moves: IntArray,
        startFen: String,
        isGothic: Boolean,
        opts: FsfOptions,
        multipv: Int,
        maxTimeMs: Long,
        applyStrength: Boolean,
        onSnapshot: (SearchSnapshot) -> Unit
    ) {
        ioMutex.withLock {
            stopRequested = false
            val posState = NativeEngine.positionState(moves, startFen)
            if (posState.isOver) {
                onSnapshot(
                    SearchSnapshot(
                        gameOver = true,
                        result = posState.result,
                        stm = posState.side,
                        finished = true,
                        isUci = true
                    )
                )
                return
            }

            ensureProcessLocked()
            configureLocked(isGothic, opts, multipv, applyStrength)

            val posCmd = buildString {
                if (startFen.isBlank() || isGothic && startFen == Variant.GOTHIC.startFen) {
                    append("position startpos")
                } else {
                    append("position fen ").append(startFen)
                }
                if (moves.isNotEmpty()) {
                    append(" moves")
                    for (m in moves) {
                        append(' ').append(NativeEngine.moveUci(m))
                    }
                }
            }
            sendLocked(posCmd)
            val goCmd = if (maxTimeMs > 0L) "go movetime $maxTimeMs" else "go infinite"
            sendLocked(goCmd)

            val pvMap = linkedMapOf<Int, MoveStat>()
            var bestDepth = 0
            var bestSelDepth = 0
            var bestNodes = 0L
            var bestNps = 0L
            var lastEmitMs = 0L
            val stm = posState.side

            fun buildSnapshot(finished: Boolean, bestmoveStr: String? = null): SearchSnapshot {
                val ordered = pvMap.entries.sortedBy { it.key }.map { it.value }.toMutableList()
                if (!bestmoveStr.isNullOrBlank() && bestmoveStr != "(none)") {
                    val bmInt = NativeEngine.parseUci(moves, startFen, bestmoveStr)
                    if (bmInt != 0) {
                        val idx = ordered.indexOfFirst { it.move == bmInt }
                        if (idx > 0) {
                            val item = ordered.removeAt(idx)
                            ordered.add(0, item)
                        } else if (idx < 0) {
                            val mark = NativeEngine.moveCheckMark(moves, startFen, bmInt)
                            ordered.add(
                                0,
                                MoveStat(
                                    move = bmInt,
                                    uci = bestmoveStr,
                                    visits = bestNodes.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
                                    frac = 1f,
                                    prior = 0f,
                                    q = 0f,
                                    d = 0.5f,
                                    w = 0.25f,
                                    l = 0.25f,
                                    mate = false,
                                    mark = mark,
                                    pv = bestmoveStr,
                                    isUci = true,
                                    depth = bestDepth,
                                    seldepth = bestSelDepth,
                                    nodes = bestNodes,
                                    nps = bestNps
                                )
                            )
                        }
                    }
                }
                val top = ordered.firstOrNull()
                val rootQ = top?.q?.toDouble() ?: 0.0
                val rootD = top?.d?.toDouble() ?: 0.5
                val rootCp = if (top != null && top.hasCp) {
                    if (stm == 0) top.cp else -top.cp
                } else 0
                val rootMate = if (top != null && top.mateIn != 0) {
                    if (stm == 0) top.mateIn else -top.mateIn
                } else 0
                return SearchSnapshot(
                    gameOver = false,
                    result = 0f,
                    stm = stm,
                    sims = bestNodes.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
                    rootQ = rootQ,
                    rootD = rootD,
                    finished = finished,
                    moves = ordered,
                    nps = bestNps.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
                    isUci = true,
                    hasCp = top?.hasCp == true,
                    rootCp = rootCp,
                    rootMateIn = rootMate,
                    depth = bestDepth,
                    seldepth = bestSelDepth,
                    nodes = bestNodes
                )
            }

            try {
                while (true) {
                    if (stopRequested) {
                        sendLocked("stop")
                    }
                    val line = reader?.readLine() ?: break
                    parseInfoString(line)
                    if (line.startsWith("bestmove ")) {
                        val bm = line.split(' ').getOrNull(1)
                        if (!stopRequested) {
                            onSnapshot(buildSnapshot(finished = true, bestmoveStr = bm))
                        }
                        break
                    }
                    if (!line.startsWith("info ") || stopRequested) continue

                    val toks = line.trim().split(Regex("\\s+"))
                    var depth = 0
                    var seldepth = 0
                    var mpv = 1
                    var hasCp = false
                    var cp = 0
                    var mateIn = 0
                    var isBound = false
                    var hasWdl = false
                    var wdlW = 0
                    var wdlD = 0
                    var wdlL = 0
                    var nodes = 0L
                    var nps = 0L
                    val pvTokens = mutableListOf<String>()

                    var i = 1
                    while (i < toks.size) {
                        when (toks[i]) {
                            "depth" -> if (i + 1 < toks.size) depth = toks[++i].toIntOrNull() ?: 0
                            "seldepth" -> if (i + 1 < toks.size) seldepth = toks[++i].toIntOrNull() ?: 0
                            "multipv" -> if (i + 1 < toks.size) mpv = toks[++i].toIntOrNull() ?: 1
                            "nodes" -> if (i + 1 < toks.size) nodes = toks[++i].toLongOrNull() ?: 0L
                            "nps" -> if (i + 1 < toks.size) nps = toks[++i].toLongOrNull() ?: 0L
                            "score" -> if (i + 2 < toks.size) {
                                val kind = toks[++i]
                                val v = toks[++i].toIntOrNull() ?: 0
                                if (kind == "cp") {
                                    hasCp = true; cp = v
                                } else if (kind == "mate") {
                                    mateIn = v
                                }
                                if (i + 1 < toks.size && (toks[i + 1] == "lowerbound" || toks[i + 1] == "upperbound")) {
                                    isBound = true
                                    i++
                                }
                            }
                            "wdl" -> if (i + 3 < toks.size) {
                                wdlW = toks[++i].toIntOrNull() ?: 0
                                wdlD = toks[++i].toIntOrNull() ?: 0
                                wdlL = toks[++i].toIntOrNull() ?: 0
                                hasWdl = true
                            }
                            "pv" -> {
                                for (j in i + 1 until toks.size) pvTokens.add(toks[j])
                                break
                            }
                        }
                        i++
                    }

                    if (pvTokens.isEmpty() || (!hasCp && mateIn == 0)) continue
                    val prev = pvMap[mpv]
                    if (isBound && prev != null && prev.depth >= depth) continue

                    val firstUci = pvTokens.first()
                    val mvInt = NativeEngine.parseUci(moves, startFen, firstUci)
                    if (mvInt == 0) continue
                    val mark = NativeEngine.moveCheckMark(moves, startFen, mvInt)

                    val w: Float
                    val d: Float
                    val l: Float
                    val q: Float
                    if (mateIn != 0) {
                        w = if (mateIn > 0) 1f else 0f
                        d = 0f
                        l = if (mateIn > 0) 0f else 1f
                        q = if (mateIn > 0) 1f else -1f
                    } else if (hasWdl && (wdlW + wdlD + wdlL) > 0) {
                        val sum = (wdlW + wdlD + wdlL).toFloat()
                        w = wdlW / sum
                        d = wdlD / sum
                        l = wdlL / sum
                        q = (w - l).coerceIn(-1f, 1f)
                    } else {
                        val wr = cpToWinrate(cp)
                        q = (2.0 * wr - 1.0).toFloat().coerceIn(-1f, 1f)
                        d = (1f - abs(q)).coerceAtLeast(0f) * 0.5f
                        w = (wr.toFloat() - 0.5f * d).coerceIn(0f, 1f)
                        l = (1f - w - d).coerceIn(0f, 1f)
                    }

                    pvMap[mpv] = MoveStat(
                        move = mvInt,
                        uci = firstUci,
                        visits = nodes.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
                        frac = 0f,
                        prior = 0f,
                        q = q,
                        d = d,
                        w = w,
                        l = l,
                        mate = mateIn > 0,
                        mark = mark,
                        pv = pvTokens.take(12).joinToString(" "),
                        isUci = true,
                        hasCp = hasCp,
                        cp = cp,
                        mateIn = mateIn,
                        depth = depth,
                        seldepth = seldepth,
                        nodes = nodes,
                        nps = nps
                    )
                    if (depth >= bestDepth) {
                        bestDepth = depth
                        bestSelDepth = maxOf(bestSelDepth, seldepth)
                    }
                    if (nodes > bestNodes) bestNodes = nodes
                    if (nps > 0L) bestNps = nps

                    val now = SystemClock.elapsedRealtime()
                    if (now - lastEmitMs >= 110L || (mpv == 1 && depth <= 4)) {
                        lastEmitMs = now
                        onSnapshot(buildSnapshot(finished = false))
                    }
                }
            } catch (e: CancellationException) {
                try {
                    sendLocked("stop")
                    while (true) {
                        val l = reader?.readLine() ?: break
                        if (l.startsWith("bestmove ")) break
                    }
                } catch (_: Throwable) {
                }
                throw e
            }
        }
    }

    companion object {
        const val NNUE_FILENAME = "capablanca-bb644ef32758.nnue"
        const val NNUE_DOWNLOAD_URL =
            "https://drive.usercontent.google.com/download?id=1FbTMVSE8MA_0hrTTcTm5edYXTH8PItHR&export=download&confirm=t"
        private const val MIN_NNUE_BYTES = 50L * 1024L * 1024L

        private fun cpToWinrate(cp: Int): Double {
            val x = (cp / 290.0).coerceIn(-20.0, 20.0)
            return 1.0 / (1.0 + exp(-x))
        }
    }
}
