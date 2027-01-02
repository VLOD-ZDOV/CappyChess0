package com.capablanca.chess.ui

import android.widget.Toast
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Backspace
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.AppController
import com.capablanca.chess.AppSection
import com.capablanca.chess.PlayMode
import com.capablanca.chess.engine.NativeEngine
import com.capablanca.chess.engine.PieceOnBoard
import com.capablanca.chess.engine.Variant

private data class PaletteTool(val label: String, val color: Int, val ptype: Int) // color=-1 eraser

@Composable
fun BoardEditorScreen(controller: AppController) {
    val context = LocalContext.current
    val focusManager = LocalFocusManager.current
    val clipboard = LocalClipboardManager.current
    val pieceStyle = LocalPieceStyle.current
    val renderer = remember(context) { PieceRenderer(context) }

    val boardMap = remember {
        mutableStateMapOf<Int, PieceOnBoard>().apply {
            NativeEngine.pieces(IntArray(0), "").forEach { put(it.square, it) }
        }
    }
    var selectedTool by remember { mutableStateOf(PaletteTool("Ластик", -1, -1)) }
    var sideToMove by remember { mutableIntStateOf(0) }
    var castleK by remember { mutableStateOf(true) }
    var castleQ by remember { mutableStateOf(true) }
    var castlek by remember { mutableStateOf(true) }
    var castleq by remember { mutableStateOf(true) }
    var flipped by remember { mutableStateOf(false) }

    fun buildFen(): String {
        val sb = StringBuilder()
        for (rank in 7 downTo 0) {
            var empty = 0
            for (file in 0 until 10) {
                val p = boardMap[rank * 10 + file]
                if (p == null) {
                    empty++
                } else {
                    if (empty > 0) { sb.append(empty); empty = 0 }
                    val ch = when (p.ptype) {
                        0 -> 'p'; 1 -> 'n'; 2 -> 'b'; 3 -> 'r'; 4 -> 'q'; 5 -> 'a'; 6 -> 'c'; else -> 'k'
                    }
                    sb.append(if (p.color == 0) ch.uppercaseChar() else ch)
                }
            }
            if (empty > 0) sb.append(empty)
            if (rank > 0) sb.append('/')
        }
        sb.append(' ').append(if (sideToMove == 0) 'w' else 'b').append(' ')
        val cStr = buildString {
            if (castleK) append('K')
            if (castleQ) append('Q')
            if (castlek) append('k')
            if (castleq) append('q')
        }
        sb.append(cStr.ifEmpty { "-" }).append(" - 0 1")
        return sb.toString()
    }

    var fenInput by remember { mutableStateOf(buildFen()) }
    fun syncFenFromBoard() {
        focusManager.clearFocus()
        fenInput = buildFen()
    }

    fun applyPreset(fen: String) {
        if (!NativeEngine.validateFen(fen)) return
        focusManager.clearFocus()
        boardMap.clear()
        NativeEngine.pieces(IntArray(0), fen).forEach { boardMap[it.square] = it }
        val st = NativeEngine.positionState(IntArray(0), fen)
        sideToMove = st.side
        val parts = fen.trim().split(Regex("\\s+"))
        val c = parts.getOrNull(2) ?: "-"
        castleK = 'K' in c
        castleQ = 'Q' in c
        castlek = 'k' in c
        castleq = 'q' in c
        fenInput = fen
    }

    val fenValid = remember(fenInput) {
        fenInput.isNotBlank() && NativeEngine.validateFen(fenInput)
    }
    val tools = remember {
        buildList {
            add(PaletteTool("Ластик", -1, -1))
            for (color in listOf(0, 1)) {
                for (ptype in listOf(7, 4, 6, 5, 3, 2, 1, 0)) {
                    add(PaletteTool("", color, ptype))
                }
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        // Presets
        Row(
            modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            OutlinedButton(onClick = { applyPreset(NativeEngine.STANDARD_CAPABLANCA_FEN) }, modifier = Modifier.height(30.dp), contentPadding = PaddingValues(horizontal = 8.dp)) {
                Text("Капабланка", fontSize = 11.sp)
            }
            OutlinedButton(onClick = { applyPreset(Variant.GOTHIC.startFen) }, modifier = Modifier.height(30.dp), contentPadding = PaddingValues(horizontal = 8.dp)) {
                Text("Готика", fontSize = 11.sp)
            }
            OutlinedButton(onClick = {
                boardMap.clear()
                boardMap[5] = PieceOnBoard(0, 7, 5)
                boardMap[75] = PieceOnBoard(1, 7, 75)
                castleK = false; castleQ = false; castlek = false; castleq = false
                syncFenFromBoard()
            }, modifier = Modifier.height(30.dp), contentPadding = PaddingValues(horizontal = 8.dp)) {
                Text("Очистить", fontSize = 11.sp)
            }
            OutlinedButton(onClick = { flipped = !flipped }, modifier = Modifier.height(30.dp), contentPadding = PaddingValues(horizontal = 8.dp)) {
                Text("Перевернуть", fontSize = 11.sp)
            }
        }

        // Editable Board
        CapablancaBoardView(
            pieces = boardMap.values.toList(),
            legalMoves = IntArray(0),
            sideToMove = sideToMove,
            lastMove = null,
            flipped = flipped,
            showArrows = false,
            arrows = emptyList(),
            inCheckKingSq = null,
            interactive = true,
            onMoveSelected = {},
            onSquareTapDirect = { sq ->
                if (selectedTool.color < 0) {
                    boardMap.remove(sq)
                } else {
                    val existing = boardMap[sq]
                    if (existing != null && existing.color == selectedTool.color && existing.ptype == selectedTool.ptype) {
                        boardMap.remove(sq)
                    } else {
                        if (selectedTool.ptype == 7) {
                            boardMap.entries.removeIf { it.value.color == selectedTool.color && it.value.ptype == 7 }
                        }
                        boardMap[sq] = PieceOnBoard(selectedTool.color, selectedTool.ptype, sq)
                    }
                }
                syncFenFromBoard()
            }
        )

        // Piece palette strip
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(CbColors.Panel)
                .horizontalScroll(rememberScrollState())
                .padding(6.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            for (t in tools) {
                val active = selectedTool == t
                Box(
                    modifier = Modifier
                        .size(40.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (active) CbColors.Accent else CbColors.Card)
                        .border(1.dp, if (active) Color.White else CbColors.Border, RoundedCornerShape(8.dp))
                        .clickable { selectedTool = t },
                    contentAlignment = Alignment.Center
                ) {
                    if (t.color < 0) {
                        Icon(Icons.AutoMirrored.Filled.Backspace, "Ластик", tint = CbColors.TextPrimary, modifier = Modifier.size(20.dp))
                    } else {
                        Canvas(modifier = Modifier.size(34.dp)) {
                            drawIntoCanvas { c ->
                                renderer.drawPiece(c.nativeCanvas, t.ptype, t.color == 0, size.width / 2f, size.height / 2f, size.width, pieceStyle)
                            }
                        }
                    }
                }
            }
        }

        // Launch actions (placed above the fold right below the piece palette)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Button(
                onClick = {
                    focusManager.clearFocus()
                    controller.startFromCustomFen(fenInput, PlayMode.ANALYZE, AppSection.ANALYSIS)
                },
                enabled = fenValid,
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 6.dp),
                modifier = Modifier.weight(1.1f)
            ) {
                Text("Анализировать", fontSize = 11.sp, maxLines = 1)
            }
            OutlinedButton(
                onClick = {
                    focusManager.clearFocus()
                    controller.startFromCustomFen(fenInput, PlayMode.PLAY_WHITE, AppSection.PLAY)
                },
                enabled = fenValid,
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 6.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Играть (Б)", fontSize = 11.sp, maxLines = 1)
            }
            OutlinedButton(
                onClick = {
                    focusManager.clearFocus()
                    controller.startFromCustomFen(fenInput, PlayMode.PLAY_BLACK, AppSection.PLAY)
                },
                enabled = fenValid,
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 6.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Играть (Ч)", fontSize = 11.sp, maxLines = 1)
            }
        }

        // Side to move + castling rights
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(CbColors.Panel)
                .padding(horizontal = 10.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("Чей ход:", color = CbColors.TextMuted, fontSize = 12.sp)
                FilterChip(
                    selected = sideToMove == 0,
                    onClick = { sideToMove = 0; syncFenFromBoard() },
                    label = { Text("Белые", fontSize = 11.sp) }
                )
                FilterChip(
                    selected = sideToMove == 1,
                    onClick = { sideToMove = 1; syncFenFromBoard() },
                    label = { Text("Чёрные", fontSize = 11.sp) }
                )
            }

            Text(
                "Права рокировки (для FEN): K/Q — белые, k/q — чёрные",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("Белые:", color = CbColors.TextMuted, fontSize = 11.sp)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.clickable { castleK = !castleK; syncFenFromBoard() }
                ) {
                    Checkbox(checked = castleK, onCheckedChange = { castleK = it; syncFenFromBoard() })
                    Text("0-0 (K)", color = CbColors.TextPrimary, fontSize = 11.sp)
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.clickable { castleQ = !castleQ; syncFenFromBoard() }
                ) {
                    Checkbox(checked = castleQ, onCheckedChange = { castleQ = it; syncFenFromBoard() })
                    Text("0-0-0 (Q)", color = CbColors.TextPrimary, fontSize = 11.sp)
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("Чёрные:", color = CbColors.TextMuted, fontSize = 11.sp)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.clickable { castlek = !castlek; syncFenFromBoard() }
                ) {
                    Checkbox(checked = castlek, onCheckedChange = { castlek = it; syncFenFromBoard() })
                    Text("0-0 (k)", color = CbColors.TextPrimary, fontSize = 11.sp)
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.clickable { castleq = !castleq; syncFenFromBoard() }
                ) {
                    Checkbox(checked = castleq, onCheckedChange = { castleq = it; syncFenFromBoard() })
                    Text("0-0-0 (q)", color = CbColors.TextPrimary, fontSize = 11.sp)
                }
            }
        }

        // FEN input + validation + clipboard actions
        Column(
            modifier = Modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            OutlinedTextField(
                value = fenInput,
                onValueChange = { fenInput = it.replace("\n", " ").replace("\r", "") },
                minLines = 1,
                maxLines = 3,
                textStyle = TextStyle(
                    color = CbColors.TextPrimary,
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace
                ),
                label = {
                    Text(
                        if (fenValid) "FEN корректен" else "Невалидный FEN (нужны оба короля)",
                        color = if (fenValid) CbColors.Good else CbColors.Danger,
                        fontSize = 12.sp
                    )
                },
                modifier = Modifier.fillMaxWidth()
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                OutlinedButton(
                    onClick = {
                        clipboard.setText(AnnotatedString(fenInput))
                        Toast.makeText(context, "FEN скопирован", Toast.LENGTH_SHORT).show()
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp),
                    modifier = Modifier.weight(1f).height(34.dp)
                ) {
                    Text("Копировать", fontSize = 11.sp, maxLines = 1)
                }
                OutlinedButton(
                    onClick = {
                        val pasted = clipboard.getText()?.text?.trim()
                        if (pasted.isNullOrEmpty()) {
                            Toast.makeText(
                                context,
                                "Буфер пуст или доступ запрещён системой",
                                Toast.LENGTH_SHORT
                            ).show()
                        } else {
                            fenInput = pasted.replace("\n", " ").replace("\r", "")
                            if (NativeEngine.validateFen(fenInput)) {
                                applyPreset(fenInput)
                            }
                        }
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp),
                    modifier = Modifier.weight(1f).height(34.dp)
                ) {
                    Text("Вставить", fontSize = 11.sp, maxLines = 1)
                }
                Button(
                    onClick = {
                        focusManager.clearFocus()
                        applyPreset(fenInput)
                    },
                    enabled = fenValid,
                    contentPadding = PaddingValues(horizontal = 8.dp),
                    modifier = Modifier.weight(1f).height(34.dp)
                ) {
                    Text("На доску", fontSize = 11.sp, maxLines = 1)
                }
            }
        }
    }
}
