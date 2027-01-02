package com.capablanca.chess.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material.icons.filled.FastForward
import androidx.compose.material.icons.filled.FastRewind
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.SkipNext
import androidx.compose.material.icons.filled.SkipPrevious
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.ActiveEngine
import com.capablanca.chess.AppController
import com.capablanca.chess.AppSection
import com.capablanca.chess.engine.MoveQuality
import com.capablanca.chess.engine.MoveStat
import com.capablanca.chess.engine.PlyReview

private fun qualityColor(q: MoveQuality): Color = when (q) {
    MoveQuality.BEST -> Color(0xFF81B64C)
    MoveQuality.GREAT -> Color(0xFF5C9CE6)
    MoveQuality.EXCELLENT -> Color(0xFF96BC4B)
    MoveQuality.GOOD -> Color(0xFFA3BE8C)
    MoveQuality.INACCURACY -> Color(0xFFE8D358)
    MoveQuality.MISTAKE -> CbColors.Warn
    MoveQuality.BLUNDER -> CbColors.Danger
}

@Composable
fun GameReviewScreen(controller: AppController) {
    val context = LocalContext.current
    var showPaste by remember { mutableStateOf(false) }
    var pasteText by remember { mutableStateOf("") }
    var showArchivePicker by remember { mutableStateOf(false) }
    var reviewTab by remember { mutableIntStateOf(0) }

    val openPgnLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            val txt = context.contentResolver.openInputStream(uri)?.bufferedReader()?.readText().orEmpty()
            controller.importMovesText(txt, AppSection.GAME_REVIEW)
        }
    }

    val kingInCheckSq = if (controller.posState.isCheck) {
        controller.pieces.firstOrNull { it.ptype == 7 && it.color == controller.posState.side }?.square
    } else null
    val lastMoveInt = if (controller.cursorPly > 0) controller.movesInt[controller.cursorPly - 1] else null

    val allReviews = controller.reviewsByPly.values.sortedBy { it.ply }
    val keyMistakes = remember(controller.reviewsByPly.size) {
        allReviews.filter { it.nag.isNotEmpty() }
    }

    val curReview = controller.reviewsByPly[controller.cursorPly]
    val playedUci = controller.movesUci.getOrNull(controller.cursorPly - 1).orEmpty()
    val bestArrow = if (curReview != null && curReview.bestMoveUci != playedUci && curReview.bestMoveInt != 0) {
        listOf(
            MoveStat(
                move = curReview.bestMoveInt,
                uci = curReview.bestMoveUci,
                visits = 1,
                frac = 1f,
                prior = 1f,
                q = 0f,
                d = 0f,
                w = curReview.bestWinPct / 100f,
                l = (100f - curReview.bestWinPct) / 100f,
                mate = false,
                mark = "",
                pv = curReview.bestMoveUci
            )
        )
    } else emptyList()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        // Top action strip
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedButton(
                onClick = { openPgnLauncher.launch(arrayOf("*/*")) },
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Icon(Icons.Default.FileOpen, null, modifier = Modifier.size(14.dp))
                Text(" PGN", fontSize = 11.sp)
            }
            OutlinedButton(
                onClick = { showPaste = true },
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Text("Вставить", fontSize = 11.sp)
            }
            OutlinedButton(
                onClick = { showArchivePicker = true },
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Text("Архив", fontSize = 11.sp)
            }
            if (controller.reviewRunning) {
                Button(
                    onClick = { controller.stopAllSearch() },
                    colors = ButtonDefaults.buttonColors(containerColor = CbColors.Danger),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                    modifier = Modifier.weight(1f).height(32.dp)
                ) {
                    Icon(Icons.Default.Stop, null, modifier = Modifier.size(15.dp))
                    Text(" Стоп", fontSize = 11.sp)
                }
            } else {
                Button(
                    onClick = { controller.startFullGameReview() },
                    enabled = controller.activeEngineReady && controller.movesInt.isNotEmpty(),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                    modifier = Modifier.weight(1f).height(32.dp)
                ) {
                    Icon(Icons.Default.Analytics, null, modifier = Modifier.size(15.dp))
                    val lbl = if (controller.activeEngine == ActiveEngine.STOCKFISH) {
                        " FSF (${controller.fsfReviewTimeMs}мс)"
                    } else {
                        " Разбор (${controller.reviewNodesPerPly})"
                    }
                    Text(lbl, fontSize = 11.sp)
                }
            }
        }

        if (controller.reviewRunning) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth().height(3.dp), color = CbColors.Warn)
        }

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
                    enabled = !controller.reviewRunning && (eng == ActiveEngine.NEURAL_NET || controller.fsfAvailable),
                    onClick = { controller.selectActiveEngine(eng) },
                    label = { Text(label, fontSize = 11.sp) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CbColors.Good,
                        selectedLabelColor = Color.Black
                    )
                )
            }
        }

        // Eval bar + result badge
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            HorizontalEvalBar(
                whiteWinPct = controller.currentEvalWhitePct(),
                scoreLabel = controller.scoreLabelForCurrent(),
                modifier = Modifier.weight(1f)
            )
            val outcome = controller.gameOutcomePgn ?: if (controller.posState.isOver) {
                when {
                    controller.posState.result > 0.5f -> "1-0"
                    controller.posState.result < -0.5f -> "0-1"
                    else -> "½-½"
                }
            } else null
            if (outcome != null) {
                Text(
                    text = outcome,
                    color = CbColors.TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 11.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(CbColors.Card)
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }
        }

        CapablancaBoardView(
            pieces = controller.pieces,
            legalMoves = controller.legalMoves,
            sideToMove = controller.posState.side,
            lastMove = lastMoveInt,
            flipped = controller.flipped,
            showArrows = bestArrow.isNotEmpty(),
            arrows = bestArrow,
            inCheckKingSq = kingInCheckSq,
            interactive = false,
            onMoveSelected = {}
        )

        // Chessis-style coach banner for current move
        if (curReview != null) {
            val qColor = qualityColor(curReview.quality)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(CbColors.Card)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = curReview.quality.symbol,
                        color = Color(0xFF15171A),
                        fontWeight = FontWeight.ExtraBold,
                        fontSize = 12.sp,
                        modifier = Modifier
                            .clip(RoundedCornerShape(5.dp))
                            .background(qColor)
                            .padding(horizontal = 6.dp, vertical = 2.dp)
                    )
                    Column {
                        val moveNum = (curReview.ply + 1) / 2
                        val dot = if (curReview.ply % 2 == 1) "$moveNum." else "$moveNum..."
                        Text(
                            text = "$dot $playedUci — ${curReview.quality.label}",
                            color = qColor,
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        val detail = if (curReview.bestMoveUci != playedUci) {
                            "Лучше: ${curReview.bestMoveUci} · потеря ${String.format("%.1f%%", curReview.winDropPct)}"
                        } else {
                            "Точность хода: ${String.format("%.0f%%", curReview.accuracy)}"
                        }
                        Text(detail, color = CbColors.TextMuted, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }
                OutlinedButton(
                    onClick = { controller.openPositionInAnalysis(controller.cursorPly) },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                    modifier = Modifier.height(28.dp)
                ) {
                    Text("Проверить", fontSize = 11.sp)
                }
            }
        } else if (controller.reviewProgressText.isNotEmpty()) {
            Text(controller.reviewProgressText, color = CbColors.TextMuted, fontSize = 11.sp)
        }

        // Navigation bar
        Row(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(CbColors.Panel),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = { controller.seekPly(0) }, modifier = Modifier.size(32.dp)) {
                Icon(Icons.Default.SkipPrevious, "В начало", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.seekPly(controller.cursorPly - 1) }, modifier = Modifier.size(32.dp)) {
                Icon(Icons.Default.FastRewind, "Назад", tint = CbColors.TextPrimary)
            }
            Text(
                "${controller.cursorPly}/${controller.movesInt.size}",
                color = CbColors.TextMuted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace
            )
            IconButton(onClick = { controller.seekPly(controller.cursorPly + 1) }, modifier = Modifier.size(32.dp)) {
                Icon(Icons.Default.FastForward, "Вперёд", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.seekPly(controller.movesInt.size) }, modifier = Modifier.size(32.dp)) {
                Icon(Icons.Default.SkipNext, "В конец", tint = CbColors.TextPrimary)
            }
            IconButton(onClick = { controller.flipped = !controller.flipped }, modifier = Modifier.size(32.dp)) {
                Icon(Icons.Default.FlipCameraAndroid, "Перевернуть", tint = CbColors.TextPrimary)
            }
        }

        EvalGraphView(
            totalPlies = controller.movesInt.size,
            cursorPly = controller.cursorPly,
            evals = controller.evalsByPly,
            reviews = controller.reviewsByPly,
            onSeekPly = { ply -> controller.seekPly(ply) }
        )

        TabRow(
            selectedTabIndex = reviewTab,
            containerColor = CbColors.Panel,
            contentColor = CbColors.TextPrimary,
            modifier = Modifier.clip(RoundedCornerShape(topStart = 8.dp, topEnd = 8.dp))
        ) {
            Tab(selected = reviewTab == 0, onClick = { reviewTab = 0 }, text = { Text("Отчёт", fontSize = 12.sp) })
            Tab(selected = reviewTab == 1, onClick = { reviewTab = 1 }, text = { Text("Ошибки (${keyMistakes.size})", fontSize = 12.sp) })
            Tab(selected = reviewTab == 2, onClick = { reviewTab = 2 }, text = { Text("Ходы (${controller.movesInt.size})", fontSize = 12.sp) })
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .clip(RoundedCornerShape(bottomStart = 8.dp, bottomEnd = 8.dp))
                .background(CbColors.Panel)
                .padding(6.dp)
        ) {
            when (reviewTab) {
                0 -> ChessisReportTab(controller, allReviews)
                1 -> {
                    if (keyMistakes.isEmpty()) {
                        Text(
                            text = if (controller.movesInt.isEmpty()) "Загрузите партию через PGN / Архив / Вставить"
                            else if (controller.reviewsByPly.isEmpty()) "Нажмите «Разбор» для анализа партии"
                            else "Грубых ошибок не обнаружено",
                            color = CbColors.TextMuted,
                            fontSize = 12.sp,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    } else {
                        LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                            items(keyMistakes) { r ->
                                val moveNum = (r.ply + 1) / 2
                                val sideTag = if (r.ply % 2 == 1) "$moveNum." else "$moveNum..."
                                val played = controller.movesUci.getOrNull(r.ply - 1) ?: ""
                                val qColor = qualityColor(r.quality)
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(CbColors.Card)
                                        .clickable { controller.seekPly(r.ply) }
                                        .padding(horizontal = 10.dp, vertical = 7.dp),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Row(
                                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            r.quality.symbol,
                                            color = Color(0xFF15171A),
                                            fontWeight = FontWeight.Bold,
                                            fontSize = 11.sp,
                                            modifier = Modifier
                                                .clip(RoundedCornerShape(4.dp))
                                                .background(qColor)
                                                .padding(horizontal = 5.dp, vertical = 1.dp)
                                        )
                                        Text(
                                            "$sideTag $played  →  ${r.bestMoveUci}",
                                            color = CbColors.TextPrimary,
                                            fontFamily = FontFamily.Monospace,
                                            fontSize = 12.sp
                                        )
                                    }
                                    Text(
                                        "-${String.format("%.1f%%", r.winDropPct)}",
                                        color = qColor,
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 12.sp
                                    )
                                }
                            }
                        }
                    }
                }
                else -> ChessisMoveTableTab(controller)
            }
        }
    }

    if (showPaste) {
        AlertDialog(
            onDismissRequest = { showPaste = false },
            containerColor = CbColors.Panel,
            title = { Text("Вставить UCI/PGN ходы", color = CbColors.TextPrimary) },
            text = {
                OutlinedTextField(
                    value = pasteText,
                    onValueChange = { pasteText = it },
                    placeholder = { Text("1. e2e4 e7e5 2. g1f3 ...", fontFamily = FontFamily.Monospace) },
                    minLines = 4,
                    maxLines = 8
                )
            },
            confirmButton = {
                Button(onClick = {
                    if (controller.importMovesText(pasteText, AppSection.GAME_REVIEW)) {
                        showPaste = false
                        pasteText = ""
                    }
                }) { Text("Загрузить") }
            },
            dismissButton = { TextButton(onClick = { showPaste = false }) { Text("Отмена") } }
        )
    }

    if (showArchivePicker) {
        AlertDialog(
            onDismissRequest = { showArchivePicker = false },
            containerColor = CbColors.Panel,
            title = { Text("Выбрать партию из архива", color = CbColors.TextPrimary) },
            text = {
                if (controller.savedGames.isEmpty()) {
                    Text("Архив пока пуст", color = CbColors.TextMuted)
                } else {
                    LazyColumn(modifier = Modifier.height(260.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                        items(controller.savedGames) { g ->
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(CbColors.Card)
                                    .clickable {
                                        controller.loadSavedGame(g, AppSection.GAME_REVIEW)
                                        showArchivePicker = false
                                    }
                                    .padding(8.dp)
                            ) {
                                Text("${g.whiteName} — ${g.blackName}", color = CbColors.TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                                Text("${g.resultPgn} · ${g.movesInt.size} п/х · ${g.dateLabel}", color = CbColors.TextMuted, fontSize = 10.sp)
                            }
                        }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { showArchivePicker = false }) { Text("Закрыть") } }
        )
    }
}

@Composable
private fun ChessisReportTab(controller: AppController, reviews: List<PlyReview>) {
    if (reviews.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text(
                text = if (controller.movesInt.isEmpty()) "Загрузите партию (PGN / Архив / Вставить)"
                else "Нажмите «Разбор» сверху, чтобы получить отчёт с точностью и классификацией ходов",
                color = CbColors.TextMuted,
                fontSize = 12.sp
            )
        }
        return
    }

    val whiteMoves = reviews.filter { it.sideToMove == 0 }
    val blackMoves = reviews.filter { it.sideToMove == 1 }
    val whiteAcc = if (whiteMoves.isNotEmpty()) whiteMoves.map { it.accuracy }.average().toFloat() else 0f
    val blackAcc = if (blackMoves.isNotEmpty()) blackMoves.map { it.accuracy }.average().toFloat() else 0f

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        // Accuracy header cards (White vs Black)
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            AccuracyCard(
                title = "Белые",
                accuracy = whiteAcc,
                bg = Color(0xFFEBEBE4),
                fg = Color(0xFF1A1C1E),
                modifier = Modifier.weight(1f)
            )
            AccuracyCard(
                title = "Чёрные",
                accuracy = blackAcc,
                bg = Color(0xFF2B2E33),
                fg = Color(0xFFECEFF4),
                modifier = Modifier.weight(1f)
            )
        }

        // Breakdown table
        val categories = listOf(
            MoveQuality.BEST,
            MoveQuality.GREAT,
            MoveQuality.EXCELLENT,
            MoveQuality.GOOD,
            MoveQuality.INACCURACY,
            MoveQuality.MISTAKE,
            MoveQuality.BLUNDER
        )
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(CbColors.Card).padding(8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            for (q in categories) {
                val wc = whiteMoves.count { it.quality == q }
                val bc = blackMoves.count { it.quality == q }
                val c = qualityColor(q)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        "$wc",
                        color = if (wc > 0) c else CbColors.TextMuted,
                        fontWeight = FontWeight.Bold,
                        fontSize = 12.sp,
                        modifier = Modifier.width(34.dp)
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(q.symbol, color = c, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                        Text(q.label, color = CbColors.TextPrimary, fontSize = 12.sp)
                    }
                    Text(
                        "$bc",
                        color = if (bc > 0) c else CbColors.TextMuted,
                        fontWeight = FontWeight.Bold,
                        fontSize = 12.sp,
                        modifier = Modifier.width(34.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun AccuracyCard(
    title: String,
    accuracy: Float,
    bg: Color,
    fg: Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(bg)
            .padding(horizontal = 10.dp, vertical = 7.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(title, color = fg.copy(alpha = 0.75f), fontSize = 11.sp)
        Text("${String.format("%.1f", accuracy)}%", color = fg, fontWeight = FontWeight.ExtraBold, fontSize = 18.sp)
    }
}

@Composable
private fun ChessisMoveTableTab(controller: AppController) {
    val ucis = controller.movesUci
    val marks = controller.moveMarks
    if (ucis.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("Ходов пока нет", color = CbColors.TextMuted, fontSize = 12.sp)
        }
        return
    }
    val rows = (ucis.indices step 2).toList()
    LazyColumn(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        items(rows) { i ->
            val moveNo = i / 2 + 1
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 1.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text(
                    "$moveNo.",
                    color = CbColors.TextMuted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.width(30.dp)
                )
                MoveCell(
                    ply = i + 1,
                    text = "${ucis[i]}${marks.getOrElse(i) { "" }}",
                    review = controller.reviewsByPly[i + 1],
                    selected = controller.cursorPly == i + 1,
                    onClick = { controller.seekPly(i + 1) },
                    modifier = Modifier.weight(1f)
                )
                if (i + 1 < ucis.size) {
                    MoveCell(
                        ply = i + 2,
                        text = "${ucis[i + 1]}${marks.getOrElse(i + 1) { "" }}",
                        review = controller.reviewsByPly[i + 2],
                        selected = controller.cursorPly == i + 2,
                        onClick = { controller.seekPly(i + 2) },
                        modifier = Modifier.weight(1f)
                    )
                } else {
                    Box(modifier = Modifier.weight(1f))
                }
            }
        }
    }
}

@Composable
private fun MoveCell(
    ply: Int,
    text: String,
    review: PlyReview?,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val bg = if (selected) CbColors.Accent.copy(alpha = 0.28f) else CbColors.Card
    val qColor = review?.let { qualityColor(it.quality) }
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 5.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = text,
            color = CbColors.TextPrimary,
            fontFamily = FontFamily.Monospace,
            fontSize = 12.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        if (review != null && qColor != null) {
            Text(
                text = review.quality.symbol,
                color = qColor,
                fontWeight = FontWeight.Bold,
                fontSize = 11.sp
            )
        }
    }
}
