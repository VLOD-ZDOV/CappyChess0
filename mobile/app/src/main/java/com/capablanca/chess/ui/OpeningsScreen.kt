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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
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
import com.capablanca.chess.engine.Variant

@Composable
fun OpeningsScreen(controller: AppController) {
    var tab by remember { mutableIntStateOf(0) }
    val lastMoveInt = if (controller.cursorPly > 0) controller.movesInt[controller.cursorPly - 1] else null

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
                    onClick = { controller.setVariantAndReset(v) },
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
            Tab(selected = tab == 0, onClick = { tab = 0 }, text = { Text("Дерево дебютов", fontSize = 12.sp) })
            Tab(selected = tab == 1, onClick = { tab = 1 }, text = { Text("Ловушки (${controller.openingTraps.size})", fontSize = 12.sp) })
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

            Row(
                modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(CbColors.Panel).padding(horizontal = 8.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = if (controller.movesUci.isEmpty()) "Начальная позиция" else controller.movesUci.take(controller.cursorPly).joinToString(" "),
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
                modifier = Modifier.fillMaxWidth().weight(1f).clip(RoundedCornerShape(8.dp)).background(CbColors.Panel).padding(6.dp)
            ) {
                val bms = controller.bookMoves
                if (bms.isEmpty()) {
                    Text("В 10-ходовой книге больше нет продолжений", color = CbColors.TextMuted, fontSize = 12.sp, modifier = Modifier.align(Alignment.Center))
                } else {
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                        itemsIndexed(bms) { _, bm ->
                            BookMoveRow(bm = bm, onClick = { controller.playMove(bm.move) })
                        }
                    }
                }
            }
        } else {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "Острые линии и ловушки из архива (≥62% побед)",
                    color = CbColors.TextMuted,
                    fontSize = 11.sp
                )
                OutlinedButton(
                    onClick = { controller.reloadTraps() },
                    contentPadding = PaddingValues(horizontal = 10.dp),
                    modifier = Modifier.height(28.dp)
                ) {
                    Text("Обновить", fontSize = 11.sp)
                }
            }

            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                items(controller.openingTraps) { trap ->
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(CbColors.Card)
                            .clickable {
                                controller.openOpeningLine(trap.fullLineUci, AppSection.ANALYSIS)
                            }
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    text = if (trap.hasBait) "ЛОВУШКА · ${trap.trapMoveUci}" else "ОСТРО · ${trap.trapMoveUci}",
                                    color = if (trap.hasBait) CbColors.Danger else CbColors.Warn,
                                    fontWeight = FontWeight.Bold,
                                    fontSize = 12.sp
                                )
                                Text(
                                    "${trap.total} парт.",
                                    color = CbColors.TextMuted,
                                    fontSize = 11.sp
                                )
                            }
                            Text(
                                text = String.format("%.1f%%", trap.winPct),
                                color = CbColors.Good,
                                fontWeight = FontWeight.Bold,
                                fontSize = 13.sp
                            )
                        }
                        Text(
                            text = "${trap.prefixUci.joinToString(" ")} → ${trap.trapMoveUci}",
                            color = CbColors.TextPrimary,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                onClick = { controller.openOpeningLine(trap.fullLineUci, AppSection.ANALYSIS) },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                                modifier = Modifier.height(28.dp)
                            ) {
                                Text("Анализ", fontSize = 11.sp)
                            }
                            OutlinedButton(
                                onClick = { controller.openOpeningLine(trap.prefixUci, AppSection.OPENINGS); tab = 0 },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                                modifier = Modifier.height(28.dp)
                            ) {
                                Text("В дерево перед ходом", fontSize = 11.sp)
                            }
                        }
                    }
                }
            }
        }
    }
}
