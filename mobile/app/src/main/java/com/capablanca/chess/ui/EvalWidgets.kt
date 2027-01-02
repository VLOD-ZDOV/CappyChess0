package com.capablanca.chess.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.engine.BookMove
import com.capablanca.chess.engine.MoveStat
import com.capablanca.chess.engine.PlyReview
import kotlin.math.roundToInt

@Composable
fun HorizontalEvalBar(
    whiteWinPct: Float,
    scoreLabel: String,
    modifier: Modifier = Modifier
) {
    val animPct by animateFloatAsState(targetValue = whiteWinPct.coerceIn(2f, 98f), label = "evalBar")
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(22.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xFF15171A))
    ) {
        Row(modifier = Modifier.fillMaxSize()) {
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .weight(animPct)
                    .background(Color(0xFFEBEBE4))
            )
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .weight(100f - animPct)
                    .background(Color(0xFF2B2E33))
            )
        }
        Text(
            text = scoreLabel,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
            color = if (animPct >= 50f) Color(0xFF1E1E1E) else Color(0xFFECEFF4),
            modifier = Modifier
                .align(if (animPct >= 50f) Alignment.CenterStart else Alignment.CenterEnd)
                .padding(horizontal = 8.dp)
        )
    }
}

@Composable
fun EvalGraphView(
    totalPlies: Int,
    cursorPly: Int,
    evals: Map<Int, Float>,
    reviews: Map<Int, PlyReview>,
    onSeekPly: (Int) -> Unit,
    modifier: Modifier = Modifier
) {
    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(74.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(CbColors.Card)
            .pointerInput(totalPlies) {
                detectTapGestures { offset ->
                    val maxP = totalPlies.coerceAtLeast(1)
                    val target = ((offset.x / size.width.coerceAtLeast(1)) * maxP).roundToInt().coerceIn(0, maxP)
                    onSeekPly(target)
                }
            }
    ) {
        val w = size.width
        val h = size.height
        val padY = 6f
        val plotH = h - 2f * padY
        fun yFor(pct: Float): Float = padY + (1f - pct.coerceIn(0f, 100f) / 100f) * plotH
        val maxP = totalPlies.coerceAtLeast(1)
        fun xFor(ply: Int): Float = (ply.toFloat() / maxP) * (w - 16f) + 8f

        val dash = PathEffect.dashPathEffect(floatArrayOf(6f, 6f))
        for (pct in listOf(25f, 50f, 75f)) {
            val y = yFor(pct)
            drawLine(
                color = if (pct == 50f) Color(0x55FFFFFF) else Color(0x28FFFFFF),
                start = Offset(0f, y),
                end = Offset(w, y),
                strokeWidth = 1f,
                pathEffect = dash
            )
        }

        val sortedPts = evals.entries.sortedBy { it.key }.map { xFor(it.key) to yFor(it.value) }
        if (sortedPts.size >= 2) {
            val y50 = yFor(50f)
            val areaPath = Path().apply {
                moveTo(sortedPts.first().first, y50)
                for ((px, py) in sortedPts) lineTo(px, py)
                lineTo(sortedPts.last().first, y50)
                close()
            }
            drawPath(areaPath, color = Color(0x33D8D8D0))

            val linePath = Path().apply {
                moveTo(sortedPts.first().first, sortedPts.first().second)
                for (i in 1 until sortedPts.size) lineTo(sortedPts[i].first, sortedPts[i].second)
            }
            drawPath(linePath, color = Color(0xFFE6E6DE), style = Stroke(width = 3f, cap = StrokeCap.Round))
        }

        for ((ply, rev) in reviews) {
            if (rev.nag.isNotEmpty()) {
                val c = when (rev.nag) {
                    "??" -> CbColors.Danger
                    "?" -> CbColors.Warn
                    else -> Color(0xFFE8D358)
                }
                drawCircle(
                    color = c,
                    radius = 5.5f,
                    center = Offset(xFor(ply), yFor(rev.whiteWinPct))
                )
            }
        }

        val cx = xFor(cursorPly.coerceIn(0, maxP))
        drawLine(
            color = CbColors.Warn,
            start = Offset(cx, 0f),
            end = Offset(cx, h),
            strokeWidth = 2.5f
        )
        val cVal = evals[cursorPly]
        if (cVal != null) {
            drawCircle(color = CbColors.Warn, radius = 5f, center = Offset(cx, yFor(cVal)))
        }
    }
}

fun formatMateLabelOrNull(stat: MoveStat): String? {
    if (stat.isUci && stat.mateIn != 0) {
        return if (stat.mateIn > 0) "#${stat.mateIn}" else "-#${-stat.mateIn}"
    }
    val tokens = stat.pv.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
    val winPct = (stat.w + 0.5f * stat.d) * 100f
    if (tokens.isNotEmpty() && tokens.last().endsWith("#")) {
        val plies = tokens.size
        if (plies % 2 == 1 && (stat.mate || winPct >= 95f)) {
            return "#${(plies + 1) / 2}"
        }
        if (plies % 2 == 0 && winPct <= 5f) {
            return "-#${plies / 2}"
        }
    }
    if (stat.mate) return "#1"
    return null
}

fun formatMoveEvalLabel(stat: MoveStat): String {
    formatMateLabelOrNull(stat)?.let { return it }
    if (stat.isUci && stat.hasCp) {
        return String.format("%+.2f", stat.cp / 100f)
    }
    return String.format("%.1f%%", (stat.w + 0.5f * stat.d) * 100f)
}

@Composable
fun AnalysisMoveCard(
    rank: Int,
    stat: MoveStat,
    onClick: () -> Unit
) {
    val stripe = CbColors.RankColors.getOrElse(rank) { CbColors.TextMuted }
    val evalLabel = formatMoveEvalLabel(stat)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(CbColors.Card)
            .clickable(onClick = onClick)
            .padding(end = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .width(4.dp)
                .height(54.dp)
                .background(stripe)
        )
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "${stat.uci}${stat.mark}",
                    color = CbColors.TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp,
                    fontFamily = FontFamily.Monospace
                )
                Text(
                    text = evalLabel,
                    color = stripe,
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
            }
            val statsText = if (stat.isUci) {
                val nStr = when {
                    stat.nodes >= 1_000_000L -> String.format("%.2fM", stat.nodes / 1_000_000.0)
                    stat.nodes >= 1_000L -> "${stat.nodes / 1_000L}k"
                    else -> "${stat.nodes}"
                }
                val npsStr = when {
                    stat.nps >= 1_000_000L -> String.format("%.2fM", stat.nps / 1_000_000.0)
                    stat.nps >= 1_000L -> "${stat.nps / 1_000L}k"
                    else -> "${stat.nps}"
                }
                "D ${stat.depth}/${stat.seldepth} · N $nStr · $npsStr nps · W ${(stat.w * 100f).toInt()}% D ${(stat.d * 100f).toInt()}% L ${(stat.l * 100f).toInt()}%"
            } else {
                "N ${stat.visits} (${(stat.frac * 100f).toInt()}%) · P ${(stat.prior * 100f).toInt()}% · Q ${String.format("%+.2f", stat.q)} · D ${(stat.d * 100f).toInt()}%"
            }
            Text(
                text = statsText,
                color = CbColors.TextMuted,
                fontSize = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = stat.pv,
                color = stripe.copy(alpha = 0.85f),
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(3.dp)
                    .clip(RoundedCornerShape(2.dp))
            ) {
                val w = stat.w.coerceAtLeast(0.001f)
                val d = stat.d.coerceAtLeast(0.001f)
                val l = stat.l.coerceAtLeast(0.001f)
                Box(modifier = Modifier.fillMaxHeight().weight(w).background(Color(0xFF4CA855)))
                Box(modifier = Modifier.fillMaxHeight().weight(d).background(Color(0xFF7D8590)))
                Box(modifier = Modifier.fillMaxHeight().weight(l).background(Color(0xFFCC544A)))
            }
        }
    }
}

@Composable
fun BookMoveRow(
    bm: BookMove,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(CbColors.Card)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text(
            text = bm.uci,
            color = CbColors.TextPrimary,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            fontSize = 14.sp,
            modifier = Modifier.width(56.dp)
        )
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                val localSuffix = if (bm.fromLocal > 0) " (+${bm.fromLocal} моб.)" else ""
                Text(
                    text = "${bm.total} парт.$localSuffix",
                    color = CbColors.TextMuted,
                    fontSize = 11.sp
                )
                Text(
                    text = String.format("%.1f%%", bm.winPct),
                    color = CbColors.Good,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 12.sp
                )
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(5.dp)
                    .clip(RoundedCornerShape(3.dp))
            ) {
                val w = bm.w.toFloat().coerceAtLeast(0.01f)
                val d = bm.d.toFloat().coerceAtLeast(0.01f)
                val l = bm.l.toFloat().coerceAtLeast(0.01f)
                Box(modifier = Modifier.fillMaxHeight().weight(w).background(Color(0xFF4CA855)))
                Box(modifier = Modifier.fillMaxHeight().weight(d).background(Color(0xFF7D8590)))
                Box(modifier = Modifier.fillMaxHeight().weight(l).background(Color(0xFFCC544A)))
            }
        }
    }
}
