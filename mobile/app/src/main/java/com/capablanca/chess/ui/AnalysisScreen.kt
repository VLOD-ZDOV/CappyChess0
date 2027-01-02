package com.capablanca.chess.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BookmarkAdd
import androidx.compose.material.icons.filled.FastForward
import androidx.compose.material.icons.filled.FastRewind
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.SkipNext
import androidx.compose.material.icons.filled.SkipPrevious
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.ActiveEngine
import com.capablanca.chess.AppController
import com.capablanca.chess.engine.Variant

@Composable
fun AnalysisScreen(controller: AppController) {
    var bottomTab by remember { mutableIntStateOf(0) }

    val kingInCheckSq = if (controller.posState.isCheck) {
        controller.pieces.firstOrNull { it.ptype == 7 && it.color == controller.posState.side }?.square
    } else null
    val lastMoveInt = if (controller.cursorPly > 0) controller.movesInt[controller.cursorPly - 1] else null

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            for (v in Variant.entries) {
                FilterChip(
                    selected = controller.variant == v && controller.customStartFen.isEmpty(),
                    onClick = { controller.setVariantAndReset(v) },
                    label = { Text(v.displayName, fontSize = 11.sp) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CbColors.Accent,
                        selectedLabelColor = Color.White
                    )
                )
            }
            if (controller.customStartFen.isNotEmpty()) {
                Text("Своя позиция", color = CbColors.Warn, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
            }
            Spacer(Modifier.weight(1f))
            Button(
                onClick = { controller.toggleAnalysis() },
                enabled = controller.activeEngineReady && !controller.reviewRunning,
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (controller.analyzing) CbColors.Danger else CbColors.Accent
                ),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 2.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Icon(
                    if (controller.analyzing) Icons.Default.Stop else Icons.Default.PlayArrow,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(4.dp))
                Text(if (controller.analyzing) "Стоп" else "Анализ", fontSize = 12.sp)
            }
        }

        // Engine selector strip: Neural Net vs Fairy-Stockfish (+ NNUE)
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            for (eng in ActiveEngine.entries) {
                val label = if (eng == ActiveEngine.STOCKFISH) {
                    if (controller.fsfNnueInstalled) "Stockfish (NNUE)" else "Stockfish (HCE)"
                } else {
                    eng.label
                }
                FilterChip(
                    selected = controller.activeEngine == eng,
                    enabled = eng == ActiveEngine.NEURAL_NET || controller.fsfAvailable,
                    onClick = { controller.selectActiveEngine(eng) },
                    label = { Text(label, fontSize = 11.sp) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CbColors.Good,
                        selectedLabelColor = Color.Black
                    )
                )
            }
        }

        HorizontalEvalBar(
            whiteWinPct = controller.currentEvalWhitePct(),
            scoreLabel = controller.scoreLabelForCurrent()
        )

        CapablancaBoardView(
            pieces = controller.pieces,
            legalMoves = controller.legalMoves,
            sideToMove = controller.posState.side,
            lastMove = lastMoveInt,
            flipped = controller.flipped,
            showArrows = true,
            arrows = controller.currentSnapshot.moves,
            inCheckKingSq = kingInCheckSq,
            interactive = !controller.posState.isOver,
            onMoveSelected = { mv -> controller.playMove(mv) }
        )

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(CbColors.Panel)
                .padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceEvenly
        ) {
            IconButton(onClick = { controller.seekPly(0) }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.SkipPrevious, "В начало", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.seekPly(controller.cursorPly - 1) }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.FastRewind, "Назад", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.seekPly(controller.cursorPly + 1) }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.FastForward, "Вперёд", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.seekPly(controller.movesInt.size) }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.SkipNext, "В конец", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.flipped = !controller.flipped }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.FlipCameraAndroid, "Перевернуть", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.newGame() }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.Refresh, "Новая", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.saveCurrentGameManually() }, modifier = Modifier.size(34.dp)) {
                Icon(Icons.Default.BookmarkAdd, "В архив", tint = CbColors.Accent)
            }
        }

        EvalGraphView(
            totalPlies = controller.movesInt.size,
            cursorPly = controller.cursorPly,
            evals = controller.evalsByPly,
            reviews = controller.reviewsByPly,
            onSeekPly = { ply -> controller.seekPly(ply) }
        )

        val statusInfo = if (controller.currentSnapshot.isUci) {
            val snap = controller.currentSnapshot
            val nStr = if (snap.nodes >= 1000L) "${snap.nodes / 1000L}k" else "${snap.nodes}"
            "${controller.activeEngineSummary()} · D ${snap.depth}/${snap.seldepth} · $nStr узл. · ${snap.nps} nps"
        } else {
            "${controller.activeEngineSummary()} · ${controller.currentSnapshot.sims} узл. · ${controller.currentSnapshot.nps} nps"
        }
        Text(
            text = statusInfo,
            color = CbColors.TextMuted,
            fontSize = 10.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )

        TabRow(
            selectedTabIndex = bottomTab,
            containerColor = CbColors.Panel,
            contentColor = CbColors.TextPrimary,
            modifier = Modifier.clip(RoundedCornerShape(topStart = 8.dp, topEnd = 8.dp))
        ) {
            Tab(selected = bottomTab == 0, onClick = { bottomTab = 0 }, text = { Text("Анализ", fontSize = 12.sp) })
            Tab(selected = bottomTab == 1, onClick = { bottomTab = 1 }, text = { Text("Книга (${controller.bookMoves.size})", fontSize = 12.sp) })
            Tab(selected = bottomTab == 2, onClick = { bottomTab = 2 }, text = { Text("Ходы (${controller.movesInt.size})", fontSize = 12.sp) })
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .background(CbColors.Panel, RoundedCornerShape(bottomStart = 8.dp, bottomEnd = 8.dp))
                .padding(6.dp)
        ) {
            when (bottomTab) {
                0 -> {
                    val lines = controller.currentSnapshot.moves
                    if (lines.isEmpty()) {
                        Text(
                            text = if (!controller.activeEngineReady) controller.activeEngineSummary()
                            else "Нажмите «Анализ», чтобы запустить расчёт позиции",
                            color = CbColors.TextMuted,
                            fontSize = 12.sp,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    } else {
                        LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                            itemsIndexed(lines.take(10)) { idx, st ->
                                AnalysisMoveCard(rank = idx, stat = st, onClick = { controller.playMove(st.move) })
                            }
                        }
                    }
                }
                1 -> {
                    val bms = controller.bookMoves
                    if (bms.isEmpty()) {
                        Text("В дебютной книге нет ходов для этой позиции", color = CbColors.TextMuted, fontSize = 12.sp, modifier = Modifier.align(Alignment.Center))
                    } else {
                        LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                            itemsIndexed(bms) { _, bm ->
                                BookMoveRow(bm = bm, onClick = { controller.playMove(bm.move) })
                            }
                        }
                    }
                }
                2 -> MoveListView(controller = controller)
            }
        }
    }
}

@Composable
fun MoveListView(controller: AppController) {
    if (controller.movesUci.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("Партия ещё не начата", color = CbColors.TextMuted, fontSize = 12.sp)
        }
        return
    }
    LazyColumn(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        val pairs = (0 until controller.movesUci.size step 2).toList()
        itemsIndexed(pairs) { _, startIdx ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("${startIdx / 2 + 1}.", color = CbColors.TextMuted, fontSize = 12.sp, modifier = Modifier.width(30.dp))
                MoveChip(
                    text = "${controller.movesUci[startIdx]}${controller.moveMarks.getOrElse(startIdx) { "" }}${controller.reviewsByPly[startIdx + 1]?.nag.orEmpty()}",
                    selected = controller.cursorPly == startIdx + 1,
                    evalPct = controller.evalsByPly[startIdx + 1],
                    onClick = { controller.seekPly(startIdx + 1) },
                    modifier = Modifier.weight(1f)
                )
                if (startIdx + 1 < controller.movesUci.size) {
                    val p2 = startIdx + 1
                    MoveChip(
                        text = "${controller.movesUci[p2]}${controller.moveMarks.getOrElse(p2) { "" }}${controller.reviewsByPly[p2 + 1]?.nag.orEmpty()}",
                        selected = controller.cursorPly == p2 + 1,
                        evalPct = controller.evalsByPly[p2 + 1],
                        onClick = { controller.seekPly(p2 + 1) },
                        modifier = Modifier.weight(1f)
                    )
                } else {
                    Spacer(Modifier.weight(1f))
                }
            }
        }
    }
}

@Composable
private fun MoveChip(
    text: String,
    selected: Boolean,
    evalPct: Float?,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(6.dp))
            .background(if (selected) CbColors.Accent else CbColors.Card)
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 5.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = text,
            color = if (selected) Color.White else CbColors.TextPrimary,
            fontFamily = FontFamily.Monospace,
            fontSize = 12.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal
        )
        if (evalPct != null) {
            Text(
                text = "${evalPct.toInt()}%",
                color = if (selected) Color.White.copy(alpha = 0.85f) else CbColors.TextMuted,
                fontSize = 10.sp
            )
        }
    }
}
