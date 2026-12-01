package com.capablanca.chess.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.AppController
import com.capablanca.chess.AppSection

@Composable
fun ArchiveScreen(controller: AppController) {
    val context = LocalContext.current
    var showPasteDialog by remember { mutableStateOf(false) }
    var pasteText by remember { mutableStateOf("") }
    var exportOnlyNew by remember { mutableStateOf(true) }

    val savePgnLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/x-chess-pgn")
    ) { uri ->
        if (uri != null) controller.writePgnToUri(uri, onlyUnexported = exportOnlyNew)
    }

    val openPgnLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            val txt = context.contentResolver.openInputStream(uri)?.bufferedReader()?.readText().orEmpty()
            controller.importMovesText(txt, AppSection.ANALYSIS)
        }
    }

    val unexportedCount = controller.savedGames.count { !it.exported }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .background(CbColors.Panel)
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                "Накоплено на телефоне: ${controller.savedGames.size} · Не выгружено: $unexportedCount",
                color = CbColors.TextPrimary,
                fontWeight = FontWeight.SemiBold,
                fontSize = 13.sp
            )
            Text(
                "Выгружается в PGN с UCI-ходами: на ПК загружается в основной архив командой:\npython import_pgn.py python_src/archive file.pgn",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(
                    onClick = { controller.shareExportedPgn(onlyUnexported = true) },
                    enabled = unexportedCount > 0,
                    contentPadding = PaddingValues(horizontal = 10.dp),
                    modifier = Modifier.height(34.dp)
                ) {
                    Icon(Icons.Default.Share, null, modifier = Modifier.size(15.dp))
                    Text(" Новые ($unexportedCount)", fontSize = 11.sp)
                }
                OutlinedButton(
                    onClick = { controller.shareExportedPgn(onlyUnexported = false) },
                    enabled = controller.savedGames.isNotEmpty(),
                    contentPadding = PaddingValues(horizontal = 10.dp),
                    modifier = Modifier.height(34.dp)
                ) {
                    Text("Все (${controller.savedGames.size})", fontSize = 11.sp)
                }
                OutlinedButton(
                    onClick = {
                        exportOnlyNew = unexportedCount > 0
                        savePgnLauncher.launch("capablanca_mobile_games.pgn")
                    },
                    enabled = controller.savedGames.isNotEmpty(),
                    contentPadding = PaddingValues(horizontal = 10.dp),
                    modifier = Modifier.height(34.dp)
                ) {
                    Text("В файл…", fontSize = 11.sp)
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = { openPgnLauncher.launch(arrayOf("*/*")) },
                modifier = Modifier.weight(1f)
            ) {
                Icon(Icons.Default.FileOpen, null, modifier = Modifier.size(16.dp))
                Text(" Открыть PGN", fontSize = 12.sp)
            }
            OutlinedButton(
                onClick = { showPasteDialog = true },
                modifier = Modifier.weight(1f)
            ) {
                Text("Вставить ходы", fontSize = 12.sp)
            }
        }

        if (controller.savedGames.isEmpty()) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(10.dp))
                    .background(CbColors.Panel)
                    .padding(16.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    "Здесь появятся сыгранные партии (против сети, с другом и сохранённые вручную).",
                    color = CbColors.TextMuted,
                    fontSize = 13.sp
                )
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                items(controller.savedGames, key = { it.id }) { g ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(CbColors.Card)
                            .clickable { controller.loadSavedGame(g, AppSection.ANALYSIS) }
                            .padding(10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text("${g.whiteName} — ${g.blackName}", color = CbColors.TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                            Text(
                                "${g.resultPgn} · ${g.movesInt.size} п/х · ${g.variantId} · ${g.dateLabel} · ${if (g.exported) "выгружено" else "новое"}",
                                color = if (g.exported) CbColors.TextMuted else CbColors.Good,
                                fontSize = 11.sp
                            )
                        }
                        IconButton(onClick = { controller.loadSavedGame(g, AppSection.GAME_REVIEW) }) {
                            Icon(Icons.Default.Analytics, "Разобрать", tint = CbColors.Accent)
                        }
                        IconButton(onClick = { controller.deleteSavedGame(g.id) }) {
                            Icon(Icons.Default.Delete, "Удалить", tint = CbColors.TextMuted)
                        }
                    }
                }
            }
        }
    }

    if (showPasteDialog) {
        AlertDialog(
            onDismissRequest = { showPasteDialog = false },
            containerColor = CbColors.Panel,
            title = { Text("Вставить партию (UCI или PGN)", color = CbColors.TextPrimary) },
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
                    if (controller.importMovesText(pasteText, AppSection.ANALYSIS)) {
                        showPasteDialog = false
                        pasteText = ""
                    }
                }) { Text("Открыть") }
            },
            dismissButton = { TextButton(onClick = { showPasteDialog = false }) { Text("Отмена") } }
        )
    }
}
