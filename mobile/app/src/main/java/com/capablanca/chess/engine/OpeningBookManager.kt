package com.capablanca.chess.engine

import android.content.Context
import com.capablanca.chess.archive.SavedGame

class OpeningBookManager(private val context: Context) {
    private val handles = mutableMapOf<Variant, Long>()

    @Synchronized
    fun init() {
        openVariant(Variant.CAPABLANCA, "capablanca_book10.cbook")
        openVariant(Variant.GOTHIC, "gothic_book10.cbook")
    }

    private fun openVariant(variant: Variant, assetName: String) {
        if (handles.containsKey(variant)) return
        try {
            context.assets.openFd(assetName).use { afd ->
                val h = NativeEngine.openBookAsset(afd)
                if (h != 0L) handles[variant] = h
            }
        } catch (_: Throwable) {
        }
    }

    fun lookup(
        moves: IntArray,
        variant: Variant,
        startFen: String,
        localGames: List<SavedGame>
    ): List<BookMove> {
        val hash = NativeEngine.positionHash(moves, startFen)
        if (hash == 0L) return emptyList()

        val base = NativeEngine.lookupBook(handles[variant] ?: 0L, hash)
        val merged = linkedMapOf<Int, MutableBook>()
        for (bm in base) {
            merged[bm.move] = MutableBook(bm.move, bm.uci, bm.w, bm.d, bm.l, 0)
        }

        val state = NativeEngine.positionState(moves, startFen)
        val stm = state.side
        val curPly = moves.size

        for (g in localGames) {
            if (g.variantId != variant.id || g.startFen != startFen) continue
            if (g.movesInt.size <= curPly) continue
            var prefixMatch = true
            for (i in 0 until curPly) {
                if (g.movesInt[i] != moves[i]) {
                    prefixMatch = false
                    break
                }
            }
            if (!prefixMatch) {
                if (curPly > 24) continue
                val sub = g.movesInt.take(curPly).toIntArray()
                if (NativeEngine.positionHash(sub, startFen) != hash) continue
            }

            val nextMv = g.movesInt[curPly]
            val pov = if (stm == 0) g.result else -g.result
            val entry = merged.getOrPut(nextMv) {
                MutableBook(nextMv, NativeEngine.moveUci(nextMv), 0, 0, 0, 0)
            }
            when {
                pov > 0 -> entry.w++
                pov < 0 -> entry.l++
                else -> entry.d++
            }
            entry.localCount++
        }

        return merged.values
            .map { BookMove(it.move, it.uci, it.w, it.d, it.l, it.localCount) }
            .sortedByDescending { it.total }
    }

    fun findTraps(variant: Variant, minGames: Int = 25, minWinPct: Int = 62): List<OpeningTrap> {
        val h = handles[variant] ?: 0L
        return NativeEngine.findBookTraps(
            handle = h,
            startFen = variant.startFen,
            minGames = if (variant == Variant.GOTHIC) minGames.coerceAtMost(8) else minGames,
            minWinPct = minWinPct,
            maxDepth = 12,
            maxResults = 30
        )
    }

    @Synchronized
    fun close() {
        handles.values.forEach { NativeEngine.closeBook(it) }
        handles.clear()
    }

    private data class MutableBook(
        val move: Int,
        val uci: String,
        var w: Int,
        var d: Int,
        var l: Int,
        var localCount: Int
    )
}
