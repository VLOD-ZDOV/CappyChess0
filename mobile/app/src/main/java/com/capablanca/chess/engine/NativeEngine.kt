package com.capablanca.chess.engine

import android.content.res.AssetFileDescriptor
import java.nio.ByteBuffer

enum class Variant(val id: String, val displayName: String, val startFen: String) {
    CAPABLANCA("capablanca", "Капабланка", ""),
    GOTHIC("gothic", "Готика", "rnbqckabnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNBQCKABNR w KQkq - 0 1")
}

data class PieceOnBoard(
    val color: Int, // 0 = white, 1 = black
    val ptype: Int, // 0=P,1=N,2=B,3=R,4=Q,5=A,6=C,7=K
    val square: Int
)

data class PositionState(
    val valid: Boolean,
    val side: Int,
    val isCheck: Boolean,
    val isOver: Boolean,
    val drawReason: Int,
    val ply: Int,
    val result: Float,
    val material: Float
)

data class MoveStat(
    val move: Int,
    val uci: String,
    val visits: Int,
    val frac: Float,
    val prior: Float,
    val q: Float,
    val d: Float,
    val w: Float,
    val l: Float,
    val mate: Boolean,
    val mark: String,
    val pv: String,
    val isUci: Boolean = false,
    val hasCp: Boolean = false,
    val cp: Int = 0,
    val mateIn: Int = 0,
    val depth: Int = 0,
    val seldepth: Int = 0,
    val nodes: Long = 0L,
    val nps: Long = 0L
)

data class SearchSnapshot(
    val gameOver: Boolean = false,
    val result: Float = 0f,
    val stm: Int = 0,
    val sims: Int = 0,
    val rootQ: Double = 0.0,
    val rootD: Double = 0.0,
    val reused: Int = 0,
    val merges: Int = 0,
    val finished: Boolean = true,
    val moves: List<MoveStat> = emptyList(),
    val nps: Int = 0,
    val isUci: Boolean = false,
    val hasCp: Boolean = false,
    val rootCp: Int = 0,
    val rootMateIn: Int = 0,
    val depth: Int = 0,
    val seldepth: Int = 0,
    val nodes: Long = 0L
)

data class BookMove(
    val move: Int,
    val uci: String,
    val w: Int,
    val d: Int,
    val l: Int,
    val fromLocal: Int = 0
) {
    val total: Int get() = w + d + l
    val winPct: Float get() = if (total > 0) (w + 0.5f * d) * 100f / total else 50f
}

data class OpeningTrap(
    val prefixUci: List<String>,
    val trapMoveUci: String,
    val w: Int,
    val d: Int,
    val l: Int,
    val hasBait: Boolean
) {
    val total: Int get() = w + d + l
    val winPct: Float get() = if (total > 0) (w + 0.5f * d) * 100f / total else 50f
    val fullLineUci: List<String> get() = prefixUci + trapMoveUci
}

interface SearchCallback {
    fun inferBatch(count: Int): Boolean
    fun onSnapshot(
        gameOver: Boolean,
        result: Float,
        stm: Int,
        sims: Int,
        rootQ: Double,
        rootD: Double,
        reused: Int,
        merges: Int,
        finished: Boolean,
        moves: IntArray,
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
    )
}

object NativeEngine {
    init {
        System.loadLibrary("capablanca_jni")
    }

    const val BOARD_FILES = 10
    const val BOARD_RANKS = 8
    const val STANDARD_CAPABLANCA_FEN =
        "rnabqkbcnr/pppppppppp/10/10/10/10/PPPPPPPPPP/RNABQKBCNR w KQkq - 0 1"

    fun moveFrom(m: Int): Int = m ushr 10
    fun moveTo(m: Int): Int = (m ushr 3) and 0x7f
    fun movePromo(m: Int): Int = m and 0x7

    private external fun nativeValidateFen(fen: String): Boolean
    private external fun nativeLegalMoves(moves: IntArray, startFen: String): IntArray
    private external fun nativePieces(moves: IntArray, startFen: String): IntArray
    private external fun nativePositionState(moves: IntArray, startFen: String): IntArray
    private external fun nativePositionHash(moves: IntArray, startFen: String): Long
    private external fun nativeMoveUci(moveInt: Int): String
    private external fun nativeParseUci(moves: IntArray, startFen: String, uci: String): Int
    private external fun nativeMoveCheckMark(moves: IntArray, startFen: String, moveInt: Int): String

    private external fun nativeOpenBookFd(fd: Int, offset: Long, length: Long): Long
    private external fun nativeLookupBook(handle: Long, hash: Long): IntArray
    private external fun nativeFindBookTraps(
        handle: Long,
        startFen: String,
        minGames: Int,
        minWinPct: Int,
        maxDepth: Int,
        maxResults: Int
    ): Array<String>
    private external fun nativeCloseBook(handle: Long)

    external fun nativeCreateTree(): Long
    external fun nativeClearTree(treeHandle: Long)
    external fun nativeFreeTree(treeHandle: Long)

    external fun nativeCreateStopFlag(): Long
    external fun nativeTriggerStopFlag(stopHandle: Long)
    external fun nativeResetStopFlag(stopHandle: Long)
    external fun nativeFreeStopFlag(stopHandle: Long)

    external fun nativeRunSearch(
        treeHandle: Long,
        stopHandle: Long,
        moves: IntArray,
        startFen: String,
        maxSims: Int,
        batchSize: Int,
        cpuct: Float,
        contempt: Float,
        inferBuffer: ByteBuffer,
        outPol: FloatArray,
        outQ: FloatArray,
        outD: FloatArray,
        outM: FloatArray,
        callback: SearchCallback
    )

    fun validateFen(fen: String): Boolean = nativeValidateFen(fen)

    fun legalMoves(moves: IntArray, startFen: String): IntArray =
        nativeLegalMoves(moves, startFen)

    fun pieces(moves: IntArray, startFen: String): List<PieceOnBoard> {
        val raw = nativePieces(moves, startFen)
        val out = ArrayList<PieceOnBoard>(raw.size / 3)
        var i = 0
        while (i + 2 < raw.size) {
            out.add(PieceOnBoard(raw[i], raw[i + 1], raw[i + 2]))
            i += 3
        }
        return out
    }

    fun positionState(moves: IntArray, startFen: String): PositionState {
        val s = nativePositionState(moves, startFen)
        return PositionState(
            valid = s[0] != 0,
            side = s[1],
            isCheck = s[2] != 0,
            isOver = s[3] != 0,
            drawReason = s[4],
            ply = s[5],
            result = s[6].toFloat(),
            material = s[7] / 2f
        )
    }

    fun positionHash(moves: IntArray, startFen: String): Long =
        nativePositionHash(moves, startFen)

    fun moveUci(moveInt: Int): String = nativeMoveUci(moveInt)

    fun parseUci(moves: IntArray, startFen: String, uci: String): Int =
        nativeParseUci(moves, startFen, uci)

    fun moveCheckMark(moves: IntArray, startFen: String, moveInt: Int): String =
        nativeMoveCheckMark(moves, startFen, moveInt)

    fun openBookAsset(afd: AssetFileDescriptor): Long =
        nativeOpenBookFd(afd.parcelFileDescriptor.fd, afd.startOffset, afd.length)

    fun lookupBook(handle: Long, hash: Long): List<BookMove> {
        if (handle == 0L) return emptyList()
        val raw = nativeLookupBook(handle, hash)
        val out = ArrayList<BookMove>(raw.size / 4)
        var i = 0
        while (i + 3 < raw.size) {
            val mv = raw[i]
            out.add(BookMove(mv, nativeMoveUci(mv), raw[i + 1], raw[i + 2], raw[i + 3]))
            i += 4
        }
        return out
    }

    fun findBookTraps(
        handle: Long,
        startFen: String,
        minGames: Int = 30,
        minWinPct: Int = 62,
        maxDepth: Int = 12,
        maxResults: Int = 30
    ): List<OpeningTrap> {
        if (handle == 0L) return emptyList()
        val lines = nativeFindBookTraps(handle, startFen, minGames, minWinPct, maxDepth, maxResults)
        return lines.mapNotNull { raw ->
            val p = raw.split('|')
            if (p.size < 6) return@mapNotNull null
            OpeningTrap(
                prefixUci = if (p[0].isBlank()) emptyList() else p[0].split(' '),
                trapMoveUci = p[1],
                w = p[2].toIntOrNull() ?: 0,
                d = p[3].toIntOrNull() ?: 0,
                l = p[4].toIntOrNull() ?: 0,
                hasBait = p[5] == "1"
            )
        }
    }

    fun closeBook(handle: Long) {
        if (handle != 0L) nativeCloseBook(handle)
    }
}
