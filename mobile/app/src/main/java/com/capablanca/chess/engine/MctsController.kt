package com.capablanca.chess.engine

import android.os.SystemClock
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class MoveQuality(val symbol: String, val label: String) {
    BEST("★", "Лучший"),
    GREAT("!", "Отличный"),
    EXCELLENT("✓", "Сильный"),
    GOOD("○", "Хороший"),
    INACCURACY("?!", "Неточность"),
    MISTAKE("?", "Ошибка"),
    BLUNDER("??", "Зевок")
}

data class PlyReview(
    val ply: Int,
    val sideToMove: Int,
    val whiteWinPct: Float,
    val bestMoveUci: String,
    val bestMoveInt: Int,
    val bestWinPct: Float,
    val playedWinPct: Float,
    val winDropPct: Float,
    val accuracy: Float,
    val quality: MoveQuality,
    val nag: String
)

class MctsController(
    private val evaluator: OnnxEvaluator,
    private val scope: CoroutineScope
) {
    private val treeHandle: Long = NativeEngine.nativeCreateTree()
    private val stopHandle: Long = NativeEngine.nativeCreateStopFlag()
    private val searchLock = Any()

    @Volatile
    private var activeJob: Job? = null

    fun stop() {
        NativeEngine.nativeTriggerStopFlag(stopHandle)
        activeJob?.cancel()
        activeJob = null
    }

    fun clearTree() {
        stop()
        scope.launch(Dispatchers.Default) {
            synchronized(searchLock) {
                NativeEngine.nativeClearTree(treeHandle)
            }
        }
    }

    fun startSearch(
        moves: IntArray,
        startFen: String,
        maxSims: Int,
        batchSize: Int = 8,
        cpuct: Float = 1.0f,
        contempt: Float = 0f,
        onSnapshot: (SearchSnapshot) -> Unit,
        onError: (String) -> Unit = {}
    ) {
        stop()
        activeJob = scope.launch(Dispatchers.Default) {
            try {
                runSearchBlocking(
                    moves = moves,
                    startFen = startFen,
                    maxSims = maxSims,
                    batchSize = batchSize,
                    cpuct = cpuct,
                    contempt = contempt,
                    onSnapshot = onSnapshot
                )
            } catch (_: CancellationException) {
            } catch (t: Throwable) {
                onError(t.message ?: "Ошибка поиска")
            }
        }
    }

    suspend fun searchOnce(
        moves: IntArray,
        startFen: String,
        sims: Int,
        batchSize: Int = 8,
        cpuct: Float = 1.0f,
        contempt: Float = 0f,
        maxTimeMs: Long = 0L,
        onProgress: (SearchSnapshot) -> Unit = {}
    ): SearchSnapshot = withContext(Dispatchers.Default) {
        var last = SearchSnapshot()
        runSearchBlocking(
            moves = moves,
            startFen = startFen,
            maxSims = sims,
            batchSize = batchSize,
            cpuct = cpuct,
            contempt = contempt,
            maxTimeMs = maxTimeMs,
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
        simsPerPly: Int,
        onProgress: (done: Int, total: Int, ply: Int, whitePct: Float, nag: String?) -> Unit
    ): Map<Int, PlyReview> = withContext(Dispatchers.Default) {
        val total = moves.size + 1
        val snapPerPly = ArrayList<SearchSnapshot>(total)

        for (ply in 0..moves.size) {
            currentCoroutineContext().ensureActive()
            val prefix = moves.copyOf(ply)
            val snap = searchOnce(prefix, startFen, simsPerPly, batchSize = 8)
            snapPerPly.add(snap)
            val whitePct = snapshotWhitePct(snap)
            onProgress(ply + 1, total, ply, whitePct, null)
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

            val wBeforeStm = if (stm == 0) snapshotWhitePct(before) else 100f - snapshotWhitePct(before)
            val wAfterStm = if (stm == 0) snapshotWhitePct(after) else 100f - snapshotWhitePct(after)
            val drop = (wBeforeStm - wAfterStm).coerceAtLeast(0f)
            val acc = (103.1668 * kotlin.math.exp(-0.04354 * drop.toDouble()) - 3.1669)
                .toFloat().coerceIn(0f, 100f)

            val isOnlyMove = playedUci == bestUci && secondBestWin != null && (wBeforeStm - secondBestWin) >= 10f
            val quality = when {
                isOnlyMove -> MoveQuality.GREAT
                playedUci == bestUci && drop < 1.5f -> MoveQuality.BEST
                drop < 2.0f -> MoveQuality.EXCELLENT
                drop < 5.0f -> MoveQuality.GOOD
                drop < 10.0f -> MoveQuality.INACCURACY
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
                whiteWinPct = snapshotWhitePct(after),
                bestMoveUci = bestUci,
                bestMoveInt = bestInt,
                bestWinPct = wBeforeStm,
                playedWinPct = wAfterStm,
                winDropPct = drop,
                accuracy = acc,
                quality = quality,
                nag = nag
            )
            onProgress(total, total, ply + 1, snapshotWhitePct(after), nag)
        }
        reviews
    }

    private fun runSearchBlocking(
        moves: IntArray,
        startFen: String,
        maxSims: Int,
        batchSize: Int,
        cpuct: Float,
        contempt: Float,
        maxTimeMs: Long = 0L,
        onSnapshot: (SearchSnapshot) -> Unit
    ) {
        synchronized(searchLock) {
            NativeEngine.nativeResetStopFlag(stopHandle)
            val startMs = SystemClock.elapsedRealtime()
            var baseSims = -1
            var inferCalls = 0

            val cb = object : SearchCallback {
                override fun inferBatch(count: Int): Boolean {
                    val ok = evaluator.inferBatch(count)
                    if (ok) {
                        inferCalls++
                        if (maxTimeMs > 0L && (inferCalls >= 2 || (inferCalls >= 1 && baseSims > 0))) {
                            if (SystemClock.elapsedRealtime() - startMs >= maxTimeMs) {
                                NativeEngine.nativeTriggerStopFlag(stopHandle)
                            }
                        }
                    }
                    return ok
                }

                override fun onSnapshot(
                    gameOver: Boolean,
                    result: Float,
                    stm: Int,
                    sims: Int,
                    rootQ: Double,
                    rootD: Double,
                    reused: Int,
                    merges: Int,
                    finished: Boolean,
                    movesArr: IntArray,
                    visits: IntArray,
                    fracs: FloatArray,
                    priors: FloatArray,
                    qs: FloatArray,
                    ds: FloatArray,
                    ws: FloatArray,
                    ls: FloatArray,
                    mates: BooleanArray,
                    marks: Array<String>,
                    pvs: Array<String>
                ) {
                    if (baseSims < 0) baseSims = reused
                    val elapsedSec = ((SystemClock.elapsedRealtime() - startMs).coerceAtLeast(1L)) / 1000.0
                    val doneNow = (sims - baseSims).coerceAtLeast(0)
                    val nps = (doneNow / elapsedSec).toInt()
                    val list = ArrayList<MoveStat>(movesArr.size)
                    for (i in movesArr.indices) {
                        val mv = movesArr[i]
                        list.add(
                            MoveStat(
                                move = mv,
                                uci = NativeEngine.moveUci(mv),
                                visits = visits[i],
                                frac = fracs[i],
                                prior = priors[i],
                                q = qs[i],
                                d = ds[i],
                                w = ws[i],
                                l = ls[i],
                                mate = mates[i],
                                mark = marks[i],
                                pv = pvs[i]
                            )
                        )
                    }
                    onSnapshot(
                        SearchSnapshot(
                            gameOver = gameOver,
                            result = result,
                            stm = stm,
                            sims = sims,
                            rootQ = rootQ,
                            rootD = rootD,
                            reused = reused,
                            merges = merges,
                            finished = finished,
                            moves = list,
                            nps = nps
                        )
                    )
                }
            }

            NativeEngine.nativeRunSearch(
                treeHandle = treeHandle,
                stopHandle = stopHandle,
                moves = moves,
                startFen = startFen,
                maxSims = maxSims,
                batchSize = batchSize,
                cpuct = cpuct,
                contempt = contempt,
                inferBuffer = evaluator.directBuffer,
                outPol = evaluator.outPol,
                outQ = evaluator.outQ,
                outD = evaluator.outD,
                outM = evaluator.outM,
                callback = cb
            )
        }
    }

    fun release() {
        stop()
        synchronized(searchLock) {
            NativeEngine.nativeFreeStopFlag(stopHandle)
            NativeEngine.nativeFreeTree(treeHandle)
        }
    }

    companion object {
        fun snapshotWhitePct(s: SearchSnapshot): Float {
            if (s.gameOver) {
                return when {
                    s.result > 0.5f -> 100f
                    s.result < -0.5f -> 0f
                    else -> 50f
                }
            }
            val qWhite = if (s.stm == 0) s.rootQ else -s.rootQ
            return ((qWhite + 1.0) * 50.0).toFloat().coerceIn(0f, 100f)
        }
    }
}
