package com.capablanca.chess.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import com.capablanca.chess.engine.MoveStat
import com.capablanca.chess.engine.NativeEngine
import com.capablanca.chess.engine.PieceOnBoard
import com.caverock.androidsvg.SVG
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

enum class PieceStyle(val label: String) {
    MERIDA("Merida (PyChess SVG)"),
    UNICODE("Классические (Unicode)")
}

val LocalPieceStyle = staticCompositionLocalOf { PieceStyle.MERIDA }

class PieceRenderer(private val context: Context) {
    private val typeface: Typeface = try {
        Typeface.createFromAsset(context.assets, "DejaVuSans.ttf")
    } catch (_: Throwable) {
        Typeface.DEFAULT
    }

    private val measurePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.typeface = this@PieceRenderer.typeface
        textSize = 200f
    }

    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

    private val unitScale: Float = run {
        val r = RectF()
        val p = Path()
        measurePaint.getTextPath("\u265A", 0, 1, 0f, 0f, p)
        p.computeBounds(r, true)
        if (r.height() > 0f) 0.78f / r.height() else 1f / 200f
    }

    private val cache = HashMap<Int, List<Pair<Path, RectF>>>()
    private val svgCache = HashMap<String, SVG?>()
    private val bmpCache = HashMap<Long, Bitmap>()

    private fun pieceAssetName(ptype: Int, isWhite: Boolean): String {
        val c = if (isWhite) "w" else "b"
        val l = when (ptype) {
            0 -> "P"
            1 -> "N"
            2 -> "B"
            3 -> "R"
            4 -> "Q"
            5 -> "A"
            6 -> "C"
            7 -> "K"
            else -> "P"
        }
        return "pieces/merida/$c$l.svg"
    }

    private fun loadSvg(ptype: Int, isWhite: Boolean): SVG? {
        val path = pieceAssetName(ptype, isWhite)
        return svgCache.getOrPut(path) {
            try {
                SVG.getFromAsset(context.assets, path)
            } catch (_: Throwable) {
                null
            }
        }
    }

    private fun meridaBitmap(ptype: Int, isWhite: Boolean, pxSize: Int): Bitmap? {
        val clamped = pxSize.coerceIn(24, 384)
        val idx = (if (isWhite) 0 else 8) + ptype.coerceIn(0, 7)
        val key = (clamped.toLong() shl 8) or idx.toLong()
        bmpCache[key]?.let { return it }
        val svg = loadSvg(ptype, isWhite) ?: return null
        if (bmpCache.size > 96) {
            bmpCache.values.forEach { if (!it.isRecycled) it.recycle() }
            bmpCache.clear()
        }
        val bmp = Bitmap.createBitmap(clamped, clamped, Bitmap.Config.ARGB_8888)
        val c = android.graphics.Canvas(bmp)
        svg.documentWidth = clamped.toFloat()
        svg.documentHeight = clamped.toFloat()
        svg.renderToCanvas(c)
        bmpCache[key] = bmp
        return bmp
    }

    private fun glyphFor(ptype: Int): String = when (ptype) {
        0 -> "\u265F"
        1 -> "\u265E"
        2 -> "\u265D"
        3 -> "\u265C"
        4 -> "\u265B"
        7 -> "\u265A"
        else -> "\u265F"
    }

    private fun buildBasePath(ch: String): Pair<Path, RectF> {
        val p = Path()
        measurePaint.getTextPath(ch, 0, ch.length, 0f, 0f, p)
        val br = RectF()
        p.computeBounds(br, true)
        return p to br
    }

    fun drawPiece(
        canvas: android.graphics.Canvas,
        ptype: Int,
        isWhite: Boolean,
        cx: Float,
        cy: Float,
        cellSize: Float,
        pieceStyle: PieceStyle = PieceStyle.MERIDA
    ) {
        if (pieceStyle == PieceStyle.MERIDA) {
            val sz = cellSize * 0.94f
            val bmp = meridaBitmap(ptype, isWhite, sz.roundToInt())
            if (bmp != null) {
                val half = sz * 0.5f
                val dst = RectF(cx - half, cy - half, cx + half, cy + half)
                canvas.drawBitmap(bmp, null, dst, bitmapPaint)
                return
            }
        }
        val layers = when (ptype) {
            5 -> listOf(
                Triple("\u265E", 0.78f, Offset(-0.15f, 0.30f)),
                Triple("\u265D", 0.82f, Offset(0.14f, 0.39f))
            )
            6 -> listOf(
                Triple("\u265E", 0.78f, Offset(-0.15f, 0.30f)),
                Triple("\u265C", 0.73f, Offset(0.14f, 0.39f))
            )
            else -> listOf(Triple(glyphFor(ptype), 1.0f, Offset(0f, 0.39f)))
        }

        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = if (isWhite) android.graphics.Color.rgb(248, 248, 244)
            else android.graphics.Color.rgb(30, 32, 36)
        }
        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeJoin = Paint.Join.ROUND
            strokeCap = Paint.Cap.ROUND
            strokeWidth = (cellSize * 0.048f).coerceAtLeast(1.8f)
            color = if (isWhite) android.graphics.Color.rgb(28, 30, 34)
            else android.graphics.Color.rgb(235, 235, 232)
        }
        val detailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeJoin = Paint.Join.ROUND
            strokeWidth = (cellSize * 0.025f).coerceAtLeast(1.1f)
            color = if (isWhite) android.graphics.Color.rgb(40, 42, 46)
            else android.graphics.Color.rgb(220, 220, 215)
        }

        val m = android.graphics.Matrix()
        val transformed = Path()
        for ((ch, scale, rel) in layers) {
            val idxKey = ch[0].code
            val pair = cache.getOrPut(idxKey) { listOf(buildBasePath(ch)) }[0]
            val src = pair.first
            val br = pair.second
            val s = unitScale * scale * cellSize
            m.reset()
            m.postTranslate(-br.centerX(), -br.bottom)
            m.postScale(s, s)
            m.postTranslate(cx + rel.x * cellSize, cy + rel.y * cellSize)
            transformed.reset()
            src.transform(m, transformed)
            canvas.drawPath(transformed, strokePaint)
            canvas.drawPath(transformed, fillPaint)
            if (!isWhite) canvas.drawPath(transformed, detailPaint)
        }
    }
}

@Composable
fun CapablancaBoardView(
    pieces: List<PieceOnBoard>,
    legalMoves: IntArray,
    sideToMove: Int,
    lastMove: Int?,
    flipped: Boolean,
    showArrows: Boolean,
    arrows: List<MoveStat>,
    inCheckKingSq: Int?,
    interactive: Boolean,
    onMoveSelected: (Int) -> Unit,
    onSquareTapDirect: ((Int) -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val pieceStyle = LocalPieceStyle.current
    val renderer = remember(context) { PieceRenderer(context) }

    var selectedSq by remember(pieces, sideToMove) { mutableStateOf<Int?>(null) }
    var dragFromSq by remember { mutableStateOf<Int?>(null) }
    var dragPos by remember { mutableStateOf<Offset?>(null) }
    var pendingPromo by remember { mutableStateOf<List<Int>?>(null) }
    var boardSizePx by remember { mutableStateOf(Size.Zero) }

    val legalFromSelected = remember(selectedSq, legalMoves) {
        val sel = selectedSq ?: return@remember emptyMap<Int, List<Int>>()
        legalMoves.asSequence()
            .filter { NativeEngine.moveFrom(it) == sel }
            .groupBy { NativeEngine.moveTo(it) }
    }

    val bestDest = remember(showArrows, arrows, selectedSq) {
        if (!showArrows) null
        else {
            val filtered = if (selectedSq != null) {
                arrows.filter { NativeEngine.moveFrom(it.move) == selectedSq }
            } else arrows
            filtered.firstOrNull()?.let { NativeEngine.moveTo(it.move) }
        }
    }

    fun sqRect(sq: Int, cell: Float): Pair<Float, Float> {
        val f = sq % 10
        val r = sq / 10
        val col = if (flipped) 9 - f else f
        val row = if (flipped) r else 7 - r
        return col * cell to row * cell
    }

    fun sqAt(pos: Offset, size: Size): Int {
        if (size.width <= 0f || size.height <= 0f) return -1
        val cell = size.width / 10f
        val col = floor(pos.x / cell).toInt()
        val row = floor(pos.y / cell).toInt()
        if (col !in 0..9 || row !in 0..7) return -1
        val f = if (flipped) 9 - col else col
        val r = if (flipped) row else 7 - row
        return r * 10 + f
    }

    fun tryCompleteMove(fromSq: Int, toSq: Int): Boolean {
        val matches = legalMoves.filter {
            NativeEngine.moveFrom(it) == fromSq && NativeEngine.moveTo(it) == toSq
        }
        if (matches.isEmpty()) return false
        selectedSq = null
        if (matches.size == 1) {
            onMoveSelected(matches[0])
        } else {
            pendingPromo = matches
        }
        return true
    }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .aspectRatio(10f / 8f)
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(pieces, legalMoves, sideToMove, flipped, interactive, onSquareTapDirect) {
                    detectTapGestures { offset ->
                        val sq = sqAt(offset, Size(size.width.toFloat(), size.height.toFloat()))
                        if (sq < 0) return@detectTapGestures
                        if (onSquareTapDirect != null) {
                            onSquareTapDirect(sq)
                            return@detectTapGestures
                        }
                        if (!interactive) return@detectTapGestures

                        val sel = selectedSq
                        if (sel != null && tryCompleteMove(sel, sq)) {
                            return@detectTapGestures
                        }

                        val clickedOwn = pieces.firstOrNull { it.square == sq && it.color == sideToMove }
                        selectedSq = if (clickedOwn != null && sel != sq) sq else null
                    }
                }
                .pointerInput(pieces, legalMoves, sideToMove, flipped, interactive, onSquareTapDirect) {
                    if (onSquareTapDirect != null) return@pointerInput
                    detectDragGestures(
                        onDragStart = { start ->
                            if (!interactive) return@detectDragGestures
                            val sq = sqAt(start, Size(size.width.toFloat(), size.height.toFloat()))
                            val own = pieces.firstOrNull { it.square == sq && it.color == sideToMove }
                            if (own != null) {
                                selectedSq = sq
                                dragFromSq = sq
                                dragPos = start
                            }
                        },
                        onDrag = { change, _ ->
                            if (dragFromSq != null) {
                                change.consume()
                                dragPos = change.position
                            }
                        },
                        onDragEnd = {
                            val from = dragFromSq
                            val pos = dragPos
                            dragFromSq = null
                            dragPos = null
                            if (interactive && from != null && pos != null) {
                                val to = sqAt(pos, boardSizePx)
                                if (to >= 0 && to != from) {
                                    tryCompleteMove(from, to)
                                }
                            }
                        },
                        onDragCancel = {
                            dragFromSq = null
                            dragPos = null
                        }
                    )
                }
        ) {
            boardSizePx = size
            val cell = size.width / 10f

            for (r in 0..7) {
                for (f in 0..9) {
                    val sq = r * 10 + f
                    val (x, y) = sqRect(sq, cell)
                    val isLight = (f + r) % 2 == 1
                    drawRect(
                        color = if (isLight) CbColors.LightSq else CbColors.DarkSq,
                        topLeft = Offset(x, y),
                        size = Size(cell, cell)
                    )
                }
            }

            if (lastMove != null && lastMove != 0) {
                for (sq in listOf(NativeEngine.moveFrom(lastMove), NativeEngine.moveTo(lastMove))) {
                    val (x, y) = sqRect(sq, cell)
                    drawRect(
                        color = Color(0x66F5D142),
                        topLeft = Offset(x, y),
                        size = Size(cell, cell)
                    )
                }
            }
            if (selectedSq != null && onSquareTapDirect == null) {
                val (x, y) = sqRect(selectedSq!!, cell)
                drawRect(
                    color = Color(0x704F8CC9),
                    topLeft = Offset(x, y),
                    size = Size(cell, cell)
                )
            }
            if (inCheckKingSq != null && inCheckKingSq >= 0) {
                val (x, y) = sqRect(inCheckKingSq, cell)
                drawRect(
                    color = Color(0x88E03C31),
                    topLeft = Offset(x, y),
                    size = Size(cell, cell)
                )
            }

            val coordLightColor = Color(0xFFF6F6E4).toArgb()
            val coordDarkColor = Color(0xFF42592C).toArgb()
            val coordPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                textSize = (cell * 0.27f).coerceAtLeast(12f)
                typeface = Typeface.DEFAULT_BOLD
            }
            drawIntoCanvas { c ->
                coordPaint.textAlign = Paint.Align.RIGHT
                for (col in 0..9) {
                    val f = if (flipped) 9 - col else col
                    val r = if (flipped) 7 else 0
                    val isLight = (f + r) % 2 == 1
                    coordPaint.color = if (isLight) coordDarkColor else coordLightColor
                    val label = ('a' + f).toString()
                    c.nativeCanvas.drawText(
                        label,
                        (col + 1) * cell - cell * 0.07f,
                        8 * cell - cell * 0.08f,
                        coordPaint
                    )
                }
                coordPaint.textAlign = Paint.Align.LEFT
                for (row in 0..7) {
                    val f = if (flipped) 9 else 0
                    val r = if (flipped) row else 7 - row
                    val isLight = (f + r) % 2 == 1
                    coordPaint.color = if (isLight) coordDarkColor else coordLightColor
                    val label = ('1' + r).toString()
                    c.nativeCanvas.drawText(
                        label,
                        cell * 0.06f,
                        row * cell + cell * 0.28f,
                        coordPaint
                    )
                }
            }

            val occupied = pieces.associateBy { it.square }
            if (onSquareTapDirect == null) {
                for (dest in legalFromSelected.keys) {
                    val (x, y) = sqRect(dest, cell)
                    val center = Offset(x + cell * 0.5f, y + cell * 0.5f)
                    val dotColor = if (dest == bestDest) Color(0xCC49B654) else Color(0x70202020)
                    if (occupied.containsKey(dest)) {
                        drawCircle(
                            color = dotColor,
                            radius = cell * 0.43f,
                            center = center,
                            style = Stroke(width = cell * 0.09f)
                        )
                    } else {
                        drawCircle(
                            color = dotColor,
                            radius = cell * 0.17f,
                            center = center
                        )
                    }
                }
            }

            drawIntoCanvas { c ->
                for (p in pieces) {
                    if (p.square == dragFromSq) continue
                    val (x, y) = sqRect(p.square, cell)
                    renderer.drawPiece(
                        c.nativeCanvas,
                        p.ptype,
                        p.color == 0,
                        x + cell * 0.5f,
                        y + cell * 0.5f,
                        cell,
                        pieceStyle
                    )
                }
            }

            if (showArrows && arrows.isNotEmpty()) {
                val shown = if (selectedSq != null) {
                    arrows.filter { NativeEngine.moveFrom(it.move) == selectedSq }.take(3)
                } else {
                    arrows.take(3)
                }
                for ((idx, st) in shown.reversed().withIndex()) {
                    val realIdx = shown.size - 1 - idx
                    val color = CbColors.RankColors.getOrElse(realIdx) { CbColors.Accent }
                        .copy(alpha = if (realIdx == 0) 0.88f else 0.72f)
                    val (fx, fy) = sqRect(NativeEngine.moveFrom(st.move), cell)
                    val (tx, ty) = sqRect(NativeEngine.moveTo(st.move), cell)
                    val p0 = Offset(fx + cell * 0.5f, fy + cell * 0.5f)
                    val p1 = Offset(tx + cell * 0.5f, ty + cell * 0.5f)
                    val badgeText = when {
                        st.isUci && st.mateIn != 0 -> if (st.mateIn > 0) "#${st.mateIn}" else "-#${-st.mateIn}"
                        st.isUci && st.hasCp -> String.format("%+.1f", st.cp / 100f)
                        else -> "${((st.w + 0.5f * st.d) * 100f).toInt()}%"
                    }
                    drawArrowWithBadge(
                        from = p0,
                        to = p1,
                        cell = cell,
                        color = color,
                        badge = badgeText,
                        showBadge = realIdx < 3
                    )
                }
            }

            val dragFrom = dragFromSq
            val dPos = dragPos
            if (dragFrom != null && dPos != null) {
                val p = occupied[dragFrom]
                if (p != null) {
                    drawIntoCanvas { c ->
                        renderer.drawPiece(
                            c.nativeCanvas,
                            p.ptype,
                            p.color == 0,
                            dPos.x,
                            dPos.y - cell * 0.15f,
                            cell * 1.18f,
                            pieceStyle
                        )
                    }
                }
            }
        }
    }

    val promoChoices = pendingPromo
    if (promoChoices != null) {
        PromotionPickerDialog(
            choices = promoChoices,
            isWhite = sideToMove == 0,
            renderer = renderer,
            pieceStyle = pieceStyle,
            onPick = { mv ->
                pendingPromo = null
                onMoveSelected(mv)
            },
            onDismiss = { pendingPromo = null }
        )
    }
}

private fun DrawScope.drawArrowWithBadge(
    from: Offset,
    to: Offset,
    cell: Float,
    color: Color,
    badge: String,
    showBadge: Boolean
) {
    val dx = to.x - from.x
    val dy = to.y - from.y
    val dist = hypot(dx, dy)
    if (dist < 4f) return
    val ux = dx / dist
    val uy = dy / dist
    val headLen = cell * 0.34f
    val endShaft = Offset(to.x - ux * headLen * 0.85f, to.y - uy * headLen * 0.85f)
    val startShaft = Offset(from.x + ux * cell * 0.18f, from.y + uy * cell * 0.18f)

    drawLine(
        color = color,
        start = startShaft,
        end = endShaft,
        strokeWidth = cell * 0.14f,
        cap = StrokeCap.Round
    )

    val angle = atan2(dy, dx)
    val leftAngle = angle + Math.PI * 0.78
    val rightAngle = angle - Math.PI * 0.78
    val left = Offset(to.x + cos(leftAngle).toFloat() * headLen, to.y + sin(leftAngle).toFloat() * headLen)
    val right = Offset(to.x + cos(rightAngle).toFloat() * headLen, to.y + sin(rightAngle).toFloat() * headLen)
    val path = androidx.compose.ui.graphics.Path().apply {
        moveTo(to.x, to.y)
        lineTo(left.x, left.y)
        lineTo(right.x, right.y)
        close()
    }
    drawPath(path = path, color = color)

    if (showBadge) {
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = android.graphics.Color.WHITE
            textSize = (cell * 0.25f).coerceAtLeast(11f)
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color.copy(alpha = 0.96f).toArgb()
        }
        val tw = textPaint.measureText(badge) + cell * 0.18f
        val th = textPaint.textSize * 1.35f
        val bx = to.x.coerceIn(tw / 2f + 2f, size.width - tw / 2f - 2f)
        val by = (to.y - cell * 0.26f).coerceIn(th / 2f + 2f, size.height - th / 2f - 2f)
        drawIntoCanvas { c ->
            val rect = RectF(bx - tw / 2f, by - th / 2f, bx + tw / 2f, by + th / 2f)
            c.nativeCanvas.drawRoundRect(rect, th * 0.45f, th * 0.45f, bgPaint)
            c.nativeCanvas.drawText(badge, bx, by + textPaint.textSize * 0.36f, textPaint)
        }
    }
}

@Composable
private fun PromotionPickerDialog(
    choices: List<Int>,
    isWhite: Boolean,
    renderer: PieceRenderer,
    pieceStyle: PieceStyle,
    onPick: (Int) -> Unit,
    onDismiss: () -> Unit
) {
    val order = mapOf(5 to 0, 7 to 1, 6 to 2, 4 to 3, 3 to 4, 2 to 5)
    val sorted = choices.sortedBy { order[NativeEngine.movePromo(it)] ?: 9 }
    val promoLabels = mapOf(5 to "Ферзь", 7 to "Канцлер", 6 to "Архиеп.", 4 to "Ладья", 3 to "Слон", 2 to "Конь")
    val promoToPtype = mapOf(5 to 4, 7 to 6, 6 to 5, 4 to 3, 3 to 2, 2 to 1)

    Dialog(onDismissRequest = onDismiss) {
        Surface(
            color = CbColors.Panel,
            shape = RoundedCornerShape(14.dp),
            tonalElevation = 8.dp
        ) {
            Column(
                modifier = Modifier.padding(16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text("Превращение пешки", color = CbColors.TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    for (mv in sorted) {
                        val pr = NativeEngine.movePromo(mv)
                        val ptype = promoToPtype[pr] ?: 4
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier
                                .weight(1f)
                                .background(CbColors.Card, RoundedCornerShape(10.dp))
                                .clickable { onPick(mv) }
                                .padding(vertical = 8.dp)
                        ) {
                            Canvas(modifier = Modifier.size(42.dp)) {
                                drawIntoCanvas { c ->
                                    renderer.drawPiece(
                                        c.nativeCanvas,
                                        ptype,
                                        isWhite,
                                        size.width / 2f,
                                        size.height / 2f,
                                        size.width,
                                        pieceStyle
                                    )
                                }
                            }
                            Text(
                                promoLabels[pr] ?: "",
                                color = CbColors.TextMuted,
                                fontSize = 10.sp
                            )
                        }
                    }
                }
            }
        }
    }
}
