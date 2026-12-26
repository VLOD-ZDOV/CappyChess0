package com.capablanca.chess.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.FastRewind
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.AppController
import com.capablanca.chess.AppSection
import com.capablanca.chess.engine.OpeningEntry
import com.capablanca.chess.engine.OpeningTheoryRepository
import com.capablanca.chess.engine.TheoryCategory
import com.capablanca.chess.engine.Variant

@Composable
fun OpeningsScreen(controller: AppController) {
    var tab by remember { mutableIntStateOf(0) }
    var selectedCategory by remember { mutableStateOf(TheoryCategory.ALL) }
    var expandedCode by remember { mutableStateOf<String?>(null) }

    val lastMoveInt = if (controller.cursorPly > 0) controller.movesInt[controller.cursorPly - 1] else null
    val currentLineUci = controller.movesUci.take(controller.cursorPly)
    val detectedOpening = remember(controller.variant, currentLineUci) {
        OpeningTheoryRepository.detectOpening(controller.variant, currentLineUci)
    }
    val allVariantEntries = remember(controller.variant) {
        OpeningTheoryRepository.entriesFor(controller.variant)
    }
    val filteredEntries = remember(controller.variant, selectedCategory) {
        OpeningTheoryRepository.entriesFor(controller.variant, selectedCategory)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            for (v in Variant.entries) {
                FilterChip(
                    selected = controller.variant == v,
                    onClick = {
                        controller.setVariantAndReset(v)
                        expandedCode = null
                    },
                    label = { Text(v.displayName, fontSize = 11.sp) }
                )
            }
            Spacer(Modifier.weight(1f))
            OutlinedButton(
                onClick = { controller.switchToAnalyzeMode() },
                contentPadding = PaddingValues(horizontal = 10.dp),
                modifier = Modifier.height(30.dp)
            ) {
                Text("В анализ", fontSize = 11.sp)
            }
        }

        TabRow(
            selectedTabIndex = tab,
            containerColor = CbColors.Panel,
            contentColor = CbColors.TextPrimary,
            modifier = Modifier.clip(RoundedCornerShape(8.dp))
        ) {
            Tab(
                selected = tab == 0,
                onClick = { tab = 0 },
                text = { Text("Дерево дебютов", fontSize = 12.sp) }
            )
            Tab(
                selected = tab == 1,
                onClick = { tab = 1 },
                text = { Text("Теория (${allVariantEntries.size})", fontSize = 12.sp) }
            )
        }

        if (tab == 0) {
            CapablancaBoardView(
                pieces = controller.pieces,
                legalMoves = controller.legalMoves,
                sideToMove = controller.posState.side,
                lastMove = lastMoveInt,
                flipped = controller.flipped,
                showArrows = false,
                arrows = emptyList(),
                inCheckKingSq = null,
                interactive = !controller.posState.isOver,
                onMoveSelected = { mv -> controller.playMove(mv) }
            )

            if (detectedOpening != null) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(CbColors.Card)
                        .border(1.dp, CbColors.Accent.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
                        .clickable {
                            selectedCategory = TheoryCategory.ALL
                            expandedCode = detectedOpening.code
                            tab = 1
                        }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "${detectedOpening.code} · ${detectedOpening.title}",
                            color = CbColors.TextPrimary,
                            fontWeight = FontWeight.Bold,
                            fontSize = 12.sp
                        )
                        Text(
                            text = "Нажмите, чтобы открыть идеи и тактику",
                            color = CbColors.Accent,
                            fontSize = 10.sp
                        )
                    }
                    Text(
                        text = detectedOpening.evalLabel,
                        color = evalBadgeColor(detectedOpening),
                        fontWeight = FontWeight.Bold,
                        fontSize = 12.sp
                    )
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(CbColors.Panel)
                    .padding(horizontal = 8.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = if (currentLineUci.isEmpty()) "Начальная позиция" else currentLineUci.joinToString(" "),
                    color = CbColors.TextPrimary,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 11.sp,
                    modifier = Modifier.weight(1f)
                )
                IconButton(onClick = { controller.seekPly(controller.cursorPly - 1) }, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Default.FastRewind, "Назад", tint = CbColors.TextPrimary)
                }
                IconButton(onClick = { controller.newGame() }, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Default.Refresh, "Сброс", tint = CbColors.TextPrimary)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(8.dp))
                    .background(CbColors.Panel)
                    .padding(6.dp)
            ) {
                val bms = controller.bookMoves
                if (bms.isEmpty()) {
                    Text(
                        "В 10-ходовой книге больше нет продолжений",
                        color = CbColors.TextMuted,
                        fontSize = 12.sp,
                        modifier = Modifier.align(Alignment.Center)
                    )
                } else {
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                        itemsIndexed(bms) { _, bm ->
                            BookMoveRow(bm = bm, onClick = { controller.playMove(bm.move) })
                        }
                    }
                }
            }
        } else {
            val introHint = if (controller.variant == Variant.CAPABLANCA) {
                "Закон 10×8: пешки i7/i2 без защиты со старта. Линии проверены FSF NNUE (глубина 18–19)."
            } else {
                "Готика: все пешки защищены, канцлер e1 и архиепископ g1 в центре — борьба за линию g."
            }
            Text(
                text = introHint,
                color = CbColors.TextMuted,
                fontSize = 11.sp,
                lineHeight = 14.sp,
                modifier = Modifier.padding(horizontal = 2.dp)
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                for (cat in TheoryCategory.entries) {
                    val cnt = if (cat == TheoryCategory.ALL) {
                        allVariantEntries.size
                    } else {
                        allVariantEntries.count { it.category == cat }
                    }
                    FilterChip(
                        selected = selectedCategory == cat,
                        onClick = { selectedCategory = cat },
                        label = { Text("${cat.label} ($cnt)", fontSize = 11.sp) }
                    )
                }
            }

            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(filteredEntries, key = { it.code }) { entry ->
                    val isExpanded = expandedCode == entry.code
                    OpeningTheoryCard(
                        entry = entry,
                        expanded = isExpanded,
                        onToggle = { expandedCode = if (isExpanded) null else entry.code },
                        onOpenAnalysis = {
                            controller.openOpeningLine(entry.movesUci, AppSection.ANALYSIS)
                        },
                        onOpenInTree = {
                            val prefix = entry.movesUci.take(entry.keyPly.coerceIn(1, entry.movesUci.size))
                            controller.openOpeningLine(prefix, AppSection.OPENINGS)
                            tab = 0
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun evalBadgeColor(entry: OpeningEntry) = when (entry.category) {
    TheoryCategory.TRAP -> CbColors.Danger
    TheoryCategory.SHARP -> CbColors.Warn
    TheoryCategory.DEFENSE -> CbColors.Accent
    else -> CbColors.Good
}

@Composable
private fun OpeningTheoryCard(
    entry: OpeningEntry,
    expanded: Boolean,
    onToggle: () -> Unit,
    onOpenAnalysis: () -> Unit,
    onOpenInTree: () -> Unit
) {
    val badgeColor = evalBadgeColor(entry)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(CbColors.Card)
            .border(
                width = 1.dp,
                color = if (expanded) badgeColor.copy(alpha = 0.65f) else CbColors.Border,
                shape = RoundedCornerShape(10.dp)
            )
            .clickable { onToggle() }
            .padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f)
            ) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(5.dp))
                        .background(badgeColor.copy(alpha = 0.2f))
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                ) {
                    Text(
                        text = entry.code,
                        color = badgeColor,
                        fontWeight = FontWeight.Bold,
                        fontSize = 11.sp
                    )
                }
                Text(
                    text = entry.title,
                    color = CbColors.TextPrimary,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = entry.evalLabel,
                    color = badgeColor,
                    fontWeight = FontWeight.Bold,
                    fontSize = 12.sp
                )
                Icon(
                    imageVector = if (expanded) Icons.Default.ExpandLess else Icons.Default.ExpandMore,
                    contentDescription = null,
                    tint = CbColors.TextMuted,
                    modifier = Modifier.size(18.dp)
                )
            }
        }

        Text(
            text = entry.subtitle,
            color = CbColors.TextMuted,
            fontSize = 11.sp
        )

        Text(
            text = entry.notation,
            color = CbColors.TextPrimary,
            fontFamily = FontFamily.Monospace,
            fontSize = 11.sp,
            lineHeight = 15.sp,
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(6.dp))
                .background(CbColors.Panel)
                .padding(horizontal = 8.dp, vertical = 5.dp)
        )

        AnimatedVisibility(visible = expanded) {
            Column(
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.padding(top = 4.dp)
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "Идея и план",
                        color = CbColors.Accent,
                        fontWeight = FontWeight.Bold,
                        fontSize = 11.sp
                    )
                    Text(
                        text = entry.idea,
                        color = CbColors.TextPrimary,
                        fontSize = 12.sp,
                        lineHeight = 16.sp
                    )
                }

                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = if (entry.category == TheoryCategory.TRAP) "Опровержение и тактика" else "Ключевая тактика",
                        color = if (entry.category == TheoryCategory.TRAP) CbColors.Danger else CbColors.Warn,
                        fontWeight = FontWeight.Bold,
                        fontSize = 11.sp
                    )
                    Text(
                        text = entry.tactics,
                        color = CbColors.TextPrimary,
                        fontSize = 12.sp,
                        lineHeight = 16.sp
                    )
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.padding(top = 2.dp)
                ) {
                    Button(
                        onClick = onOpenAnalysis,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 2.dp),
                        modifier = Modifier.height(30.dp)
                    ) {
                        Text("В анализ", fontSize = 11.sp)
                    }
                    OutlinedButton(
                        onClick = onOpenInTree,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 2.dp),
                        modifier = Modifier.height(30.dp)
                    ) {
                        Text(
                            text = if (entry.category == TheoryCategory.TRAP) "К моменту ловушки" else "Разыграть на доске",
                            fontSize = 11.sp
                        )
                    }
                }
            }
        }
    }
}
