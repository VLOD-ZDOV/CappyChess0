package com.capablanca.chess.ui

import android.Manifest
import android.bluetooth.BluetoothAdapter
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BookmarkAdd
import androidx.compose.material.icons.filled.Flag
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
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
import androidx.core.content.ContextCompat
import com.capablanca.chess.ActiveEngine
import com.capablanca.chess.AppController
import com.capablanca.chess.AppSection
import com.capablanca.chess.PlayMode
import com.capablanca.chess.TimeControlPreset
import com.capablanca.chess.TransportKind
import com.capablanca.chess.engine.Variant
import com.capablanca.chess.multiplayer.ConnectionState
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.random.Random

@Composable
fun PlayScreen(controller: AppController) {
    val context = LocalContext.current
    var playTarget by remember(controller.playMode) {
        mutableIntStateOf(if (controller.playMode == PlayMode.FRIEND) 1 else 0)
    }
    var kind by remember { mutableStateOf(controller.activeTransport) }
    var hostAsWhite by remember { mutableStateOf(true) }
    var manualAddress by remember {
        mutableStateOf(controller.wifiTransport.defaultManualAddress(controller.discoveredWifiPeers))
    }
    var manualEdited by remember { mutableStateOf(false) }
    var permNote by remember { mutableStateOf("") }

    // Pre-game setup state (does not mutate or launch an active game until tapped)
    var chosenVariant by remember { mutableStateOf(controller.variant) }
    var colorChoice by remember { mutableIntStateOf(0) } // 0 = white, 1 = black, 2 = random
    var chosenTc by remember { mutableStateOf(controller.timeControl) }

    val suggestedIps = remember(controller.discoveredWifiPeers, controller.connState, kind) {
        if (kind == TransportKind.WIFI) {
            controller.wifiTransport.suggestedConnectAddresses(controller.discoveredWifiPeers)
        } else {
            emptyList()
        }
    }
    LaunchedEffect(controller.discoveredWifiPeers, kind) {
        if (kind == TransportKind.WIFI && (!manualEdited || manualAddress.isBlank() || manualAddress.endsWith("."))) {
            val cand = controller.wifiTransport.defaultManualAddress(controller.discoveredWifiPeers)
            if (cand.isNotBlank()) manualAddress = cand
        }
    }

    val btPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        permNote = if (grants.values.any { !it }) "Нужны разрешения Bluetooth" else ""
    }

    fun ensureBtPermissions(): Boolean {
        val needed = if (Build.VERSION.SDK_INT >= 31) {
            arrayOf(
                Manifest.permission.BLUETOOTH_CONNECT,
                Manifest.permission.BLUETOOTH_SCAN,
                Manifest.permission.BLUETOOTH_ADVERTISE
            )
        } else {
            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(context, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            btPermLauncher.launch(missing.toTypedArray())
            return false
        }
        return true
    }

    if (controller.playInSetup) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(CbColors.Bg)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            // Mode selector: vs AI or vs Friend
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                FilterChip(
                    selected = playTarget == 0,
                    onClick = { playTarget = 0 },
                    label = { Text("Против сети", fontSize = 12.sp) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CbColors.Good,
                        selectedLabelColor = Color.Black
                    )
                )
                FilterChip(
                    selected = playTarget == 1,
                    onClick = { playTarget = 1 },
                    label = { Text("С другом (Wi-Fi / BT)", fontSize = 12.sp) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CbColors.Accent,
                        selectedLabelColor = Color.White
                    )
                )
            }

            if (playTarget == 1) {
                if (controller.connState == ConnectionState.CONNECTED) {
                    Button(
                        onClick = { controller.resumeActivePlayGame() },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("Вернуться в игру с другом")
                    }
                }
                FriendLobbyPanel(
                    controller = controller,
                    kind = kind,
                    onKindChange = { kind = it; controller.activeTransport = it },
                    hostAsWhite = hostAsWhite,
                    onHostColor = { hostAsWhite = it },
                    chosenTc = chosenTc,
                    onTcChange = { chosenTc = it },
                    manualAddress = manualAddress,
                    onManualAddress = {
                        manualAddress = it
                        manualEdited = true
                    },
                    suggestedIps = suggestedIps,
                    permNote = permNote,
                    onHost = {
                        if (kind == TransportKind.BLUETOOTH && !ensureBtPermissions()) return@FriendLobbyPanel
                        controller.hostGame(kind, hostAsWhite, chosenTc)
                    },
                    onDiscover = {
                        if (kind == TransportKind.BLUETOOTH && !ensureBtPermissions()) return@FriendLobbyPanel
                        controller.discoverPeers(kind)
                    },
                    onJoin = { epId -> controller.joinPeer(kind, epId) },
                    onMakeDiscoverable = {
                        if (!ensureBtPermissions()) return@FriendLobbyPanel
                        context.startActivity(
                            Intent(BluetoothAdapter.ACTION_REQUEST_DISCOVERABLE)
                                .putExtra(BluetoothAdapter.EXTRA_DISCOVERABLE_DURATION, 180)
                        )
                    },
                    modifier = Modifier.weight(1f)
                )
            } else {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    if (controller.hasResumablePlayGame()) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .background(CbColors.Card)
                                .padding(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Незавершённая партия", color = CbColors.TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                                Text(
                                    "${controller.variant.displayName} · ${(controller.movesInt.size + 1) / 2} ход.",
                                    color = CbColors.TextMuted,
                                    fontSize = 11.sp
                                )
                            }
                            Button(onClick = { controller.resumeActivePlayGame() }) {
                                Text("Продолжить", fontSize = 12.sp)
                            }
                        }
                    }

                    // Variant + brief rules card
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(CbColors.Panel)
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text("Вариант и правила", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (v in Variant.entries) {
                                FilterChip(
                                    selected = chosenVariant == v,
                                    onClick = { chosenVariant = v },
                                    label = { Text("${v.displayName} (10×8)", fontSize = 12.sp) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = CbColors.Accent,
                                        selectedLabelColor = Color.White
                                    )
                                )
                            }
                        }
                        HorizontalDivider(color = CbColors.Border)
                        Text(
                            "• Доска 10×8 (a–j, 1–8). К обычным фигурам добавлены Архиепископ (A = слон + конь) и Канцлер (C = ладья + конь).",
                            color = CbColors.TextMuted,
                            fontSize = 11.sp
                        )
                        Text(
                            "• Рокировка: король перемещается на 3 клетки к ладье. В «Готике» король и ферзь в начале поменяны местами с A и C.",
                            color = CbColors.TextMuted,
                            fontSize = 11.sp
                        )
                        Text(
                            "• Пешка на последней горизонтали может превратиться также в Архиепископа или Канцлера.",
                            color = CbColors.TextMuted,
                            fontSize = 11.sp
                        )
                    }

                    // Color selection card
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(CbColors.Panel)
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text("Цвет фигур", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            FilterChip(
                                selected = colorChoice == 0,
                                onClick = { colorChoice = 0 },
                                label = { Text("Белые", fontSize = 12.sp) }
                            )
                            FilterChip(
                                selected = colorChoice == 1,
                                onClick = { colorChoice = 1 },
                                label = { Text("Чёрные", fontSize = 12.sp) }
                            )
                            FilterChip(
                                selected = colorChoice == 2,
                                onClick = { colorChoice = 2 },
                                label = { Text("Случайно", fontSize = 12.sp) }
                            )
                        }
                    }

                    // Time control selection card
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(CbColors.Panel)
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text("Контроль времени", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp)
                        val tcRows = listOf(
                            listOf(
                                TimeControlPreset.UNLIMITED,
                                TimeControlPreset.BULLET_1_0,
                                TimeControlPreset.BULLET_1_1,
                                TimeControlPreset.BULLET_2_1
                            ),
                            listOf(
                                TimeControlPreset.BLITZ_3_0,
                                TimeControlPreset.BLITZ_3_2,
                                TimeControlPreset.BLITZ_5_0
                            ),
                            listOf(
                                TimeControlPreset.RAPID_10_0,
                                TimeControlPreset.RAPID_10_5,
                                TimeControlPreset.RAPID_15_10
                            )
                        )
                        for (tcRow in tcRows) {
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                for (tc in tcRow) {
                                    FilterChip(
                                        selected = chosenTc == tc,
                                        onClick = { chosenTc = tc },
                                        label = { Text(tc.label, fontSize = 12.sp) },
                                        colors = FilterChipDefaults.filterChipColors(
                                            selectedContainerColor = CbColors.Accent,
                                            selectedLabelColor = Color.White
                                        )
                                    )
                                }
                            }
                        }
                        if (chosenTc.isTimed) {
                            Text(
                                "Контроль ${chosenTc.label}: ${chosenTc.baseSec / 60} мин" +
                                    if (chosenTc.incSec > 0) " + ${chosenTc.incSec} с/ход" else "",
                                color = CbColors.TextMuted,
                                fontSize = 11.sp
                            )
                        }
                    }

                    // Network strength & behavior card
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(CbColors.Panel)
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Движок и сила игры", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp)
                            TextButton(
                                onClick = { controller.navigateTo(AppSection.SETTINGS) },
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                            ) {
                                Text("Все настройки", fontSize = 11.sp)
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (eng in ActiveEngine.entries) {
                                val label = if (eng == ActiveEngine.STOCKFISH) {
                                    if (controller.fsfNnueInstalled) "Stockfish (NNUE)" else "Stockfish (HCE)"
                                } else {
                                    "Нейросеть"
                                }
                                FilterChip(
                                    selected = controller.activeEngine == eng,
                                    enabled = eng == ActiveEngine.NEURAL_NET || controller.fsfAvailable,
                                    onClick = { controller.selectActiveEngine(eng) },
                                    label = { Text(label, fontSize = 12.sp) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = CbColors.Good,
                                        selectedLabelColor = Color.Black
                                    )
                                )
                            }
                        }
                        Text(
                            "Активно: ${controller.activeEngineSummary()}",
                            color = if (controller.activeEngineReady) CbColors.Good else CbColors.Warn,
                            fontSize = 11.sp
                        )
                        if (controller.activeEngine == ActiveEngine.STOCKFISH) {
                            Text(
                                if (controller.fsfLimitElo) "Ограничение силы: ${controller.fsfElo} Elo"
                                else "Skill Level: ${controller.fsfSkillLevel} (20 = полная сила)",
                                color = CbColors.TextPrimary,
                                fontSize = 12.sp
                            )
                            Slider(
                                value = controller.fsfSkillLevel.toFloat(),
                                onValueChange = {
                                    controller.fsfLimitElo = false
                                    controller.fsfSkillLevel = it.roundToInt()
                                },
                                onValueChangeFinished = { controller.saveFsfPrefs() },
                                valueRange = -20f..20f
                            )
                            Text(
                                "Время хода: ${controller.fsfMoveTimeMs} мс",
                                color = CbColors.TextPrimary,
                                fontSize = 12.sp
                            )
                            Slider(
                                value = controller.fsfMoveTimeMs.toFloat(),
                                onValueChange = { controller.fsfMoveTimeMs = (it / 100f).roundToInt() * 100 },
                                onValueChangeFinished = { controller.saveFsfPrefs() },
                                valueRange = 100f..3000f
                            )
                            if (!controller.fsfNnueInstalled) {
                                Text(
                                    "NNUE ещё не скачана (используется HCE). Скачать NNUE (97 МБ) можно в Настройках.",
                                    color = CbColors.Warn,
                                    fontSize = 11.sp
                                )
                            }
                        } else {
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                val presets = listOf(
                                    Triple("Новичок", 1, 1.15f),
                                    Triple("Любитель", 10, 0.6f),
                                    Triple("Сильный", 100, 0f),
                                    Triple("Макс", 400, 0f)
                                )
                                for ((label, nodes, temp) in presets) {
                                    val selected = controller.playNodes == nodes &&
                                        abs(controller.playTemp - temp) < 0.05f
                                    FilterChip(
                                        selected = selected,
                                        onClick = {
                                            controller.playNodes = nodes
                                            controller.playTemp = temp
                                        },
                                        label = { Text(label, fontSize = 12.sp) }
                                    )
                                }
                            }
                            Text(
                                "Сила игры: ${controller.playNodes} узл./ход" +
                                    if (controller.playTemp > 0.05f) " · мягкий режим" else "",
                                color = CbColors.TextPrimary,
                                fontSize = 12.sp
                            )
                            Slider(
                                value = controller.playNodes.toFloat(),
                                onValueChange = { controller.playNodes = AppController.snapPlayNodes(it) },
                                valueRange = 1f..1600f
                            )
                            Text(
                                if (chosenTc.isTimed) {
                                    "В режиме на время сеть сама распределяет время на ход по остатку на часах."
                                } else {
                                    "Новичок (1 узел + мягкий выбор) — для ~1000 Эло · 50 — уже очень сильно · 200–800 — максимум."
                                },
                                color = CbColors.TextMuted,
                                fontSize = 11.sp
                            )
                        }
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { controller.showHintsWhenPlaying = !controller.showHintsWhenPlaying }
                        ) {
                            Checkbox(
                                checked = controller.showHintsWhenPlaying,
                                onCheckedChange = { controller.showHintsWhenPlaying = it }
                            )
                            Column {
                                Text("Подсказки на моём ходу", color = CbColors.TextPrimary, fontSize = 12.sp)
                                Text(
                                    "Показывать стрелки лучшего ответа во время вашей партии.",
                                    color = CbColors.TextMuted,
                                    fontSize = 10.sp
                                )
                            }
                        }
                    }

                    Button(
                        onClick = {
                            val asWhite = when (colorChoice) {
                                0 -> true
                                1 -> false
                                else -> Random.nextBoolean()
                            }
                            controller.startPlayVsAi(asWhite = asWhite, v = chosenVariant, tc = chosenTc)
                        },
                        enabled = controller.activeEngineReady,
                        colors = ButtonDefaults.buttonColors(containerColor = CbColors.Good),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, tint = Color.Black)
                        Text(
                            if (controller.activeEngineReady) "Начать партию" else "Загрузка движка…",
                            color = Color.Black,
                            fontWeight = FontWeight.Bold,
                            fontSize = 15.sp
                        )
                    }
                }
            }
        }
        return
    }

    // ── Active Game Screen ────────────────────────────────────────────────────
    val kingInCheckSq = if (controller.posState.isCheck) {
        controller.pieces.firstOrNull { it.ptype == 7 && it.color == controller.posState.side }?.square
    } else null
    val lastMoveInt = if (controller.cursorPly > 0) controller.movesInt[controller.cursorPly - 1] else null

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        if (controller.engineThinking) {
            if (!controller.timeControl.isTimed && controller.playNodes > 1 && controller.aiThinkSims > 0) {
                val frac = (controller.aiThinkSims.toFloat() / controller.playNodes.toFloat()).coerceIn(0f, 1f)
                LinearProgressIndicator(
                    progress = { frac },
                    modifier = Modifier.fillMaxWidth().height(3.dp),
                    color = CbColors.Good
                )
            } else {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth().height(3.dp), color = CbColors.Good)
            }
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(CbColors.Card)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            val statusTxt = when {
                controller.gameOutcomePgn != null -> {
                    val reason = controller.gameOutcomeReason.ifBlank { "окончена" }
                    "Партия завершена · ${controller.gameOutcomePgn} ($reason)"
                }
                controller.posState.isOver -> "Партия завершена · ${if (controller.posState.result > 0) "1-0" else if (controller.posState.result < 0) "0-1" else "½-½"}"
                controller.engineThinking -> when {
                    controller.timeControl.isTimed -> {
                        if (controller.aiThinkSims > 0) {
                            "Сеть думает: ${controller.aiThinkSims} узл. · ${controller.aiThinkNps} узл/с"
                        } else {
                            "Сеть думает…"
                        }
                    }
                    controller.playNodes > 1 -> {
                        if (controller.aiThinkSims > 0) {
                            "Сеть думает: ${controller.aiThinkSims} / ${controller.playNodes} узл. · ${controller.aiThinkNps} узл/с"
                        } else {
                            "Сеть думает: 0 / ${controller.playNodes} узл.…"
                        }
                    }
                    else -> "Сеть думает…"
                }
                playTarget == 1 -> {
                    val turnTxt = if (controller.isLocalHumanTurn()) "ваш ход" else "ход ${controller.remotePeerName}"
                    "С другом (${if (controller.localPlaysWhiteInMp) "белые" else "чёрные"}) · $turnTxt"
                }
                else -> "Ваш ход · ${controller.variant.displayName} (${if (controller.playMode == PlayMode.PLAY_WHITE) "белые" else "чёрные"})"
            }
            Text(
                statusTxt,
                color = CbColors.TextPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            if (playTarget == 1 && controller.pendingDrawOffer) {
                TextButton(onClick = { controller.acceptDrawFriend() }) {
                    Text("Принять ничью", color = CbColors.Good, fontSize = 11.sp)
                }
            }
        }

        if (controller.timeControl.isTimed) {
            val topSide = if (controller.flipped) 0 else 1
            val topMs = if (topSide == 0) controller.whiteClockMs else controller.blackClockMs
            val topActive = controller.clockRunning && controller.clockActiveSide == topSide
            ClockBar(
                label = if (topSide == 0) "Белые" else "Чёрные",
                ms = topMs,
                active = topActive
            )
        }

        CapablancaBoardView(
            pieces = controller.pieces,
            legalMoves = controller.legalMoves,
            sideToMove = controller.posState.side,
            lastMove = lastMoveInt,
            flipped = controller.flipped,
            showArrows = controller.shouldShowEngineHints(),
            arrows = if (controller.shouldShowEngineHints()) controller.currentSnapshot.moves else emptyList(),
            inCheckKingSq = kingInCheckSq,
            interactive = controller.isBoardInteractive(),
            onMoveSelected = { mv -> controller.playMove(mv) }
        )

        if (controller.timeControl.isTimed) {
            val botSide = if (controller.flipped) 1 else 0
            val botMs = if (botSide == 0) controller.whiteClockMs else controller.blackClockMs
            val botActive = controller.clockRunning && controller.clockActiveSide == botSide
            ClockBar(
                label = if (botSide == 0) "Белые" else "Чёрные",
                ms = botMs,
                active = botActive
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(CbColors.Panel)
                .padding(horizontal = 8.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row {
                IconButton(onClick = { controller.flipped = !controller.flipped }, modifier = Modifier.size(34.dp)) {
                    Icon(Icons.Default.FlipCameraAndroid, "Перевернуть", tint = CbColors.TextPrimary)
                }
                IconButton(onClick = { controller.saveCurrentGameManually() }, modifier = Modifier.size(34.dp)) {
                    Icon(Icons.Default.BookmarkAdd, "В архив", tint = CbColors.Accent)
                }
                IconButton(onClick = { controller.resignCurrentGame() }, modifier = Modifier.size(34.dp)) {
                    Icon(Icons.Default.Flag, "Сдаться", tint = CbColors.Danger)
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                if (playTarget == 1) {
                    OutlinedButton(onClick = { controller.offerDrawFriend() }, modifier = Modifier.height(32.dp)) {
                        Text("Ничья", fontSize = 11.sp)
                    }
                    OutlinedButton(onClick = {
                        controller.disconnectFriend()
                        controller.openPlaySetup()
                    }, modifier = Modifier.height(32.dp)) {
                        Text("Выйти", color = CbColors.Danger, fontSize = 11.sp)
                    }
                } else {
                    OutlinedButton(
                        onClick = { controller.openPlaySetup() },
                        modifier = Modifier.height(32.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp)
                    ) {
                        Icon(Icons.Default.Tune, contentDescription = null, modifier = Modifier.size(14.dp))
                        Text(" Настройки / Новая", fontSize = 11.sp)
                    }
                }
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
            MoveListView(controller)
        }
    }

    if (controller.showGameOverDialog && controller.gameOutcomePgn != null) {
        val pgn = controller.gameOutcomePgn!!
        val title = when (pgn) {
            "1-0" -> "Победа белых · 1-0"
            "0-1" -> "Победа чёрных · 0-1"
            else -> "Ничья · ½-½"
        }
        AlertDialog(
            onDismissRequest = { controller.dismissGameOverDialog() },
            containerColor = CbColors.Panel,
            title = { Text(title, color = CbColors.TextPrimary, fontWeight = FontWeight.Bold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    val reason = controller.gameOutcomeReason.ifBlank { "партия завершена" }
                    Text("Причина: $reason", color = CbColors.TextPrimary, fontSize = 14.sp)
                    Text("Ходов: ${(controller.movesInt.size + 1) / 2} (${controller.movesInt.size} п/х)", color = CbColors.TextMuted, fontSize = 12.sp)
                }
            },
            confirmButton = {
                Button(onClick = { controller.openGameReviewAndAnalyze() }) {
                    Text("Разбор партии")
                }
            },
            dismissButton = {
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    TextButton(onClick = {
                        controller.dismissGameOverDialog()
                        if (playTarget == 1) controller.startNewFriendMatch() else controller.openPlaySetup()
                    }) { Text("Новая") }
                    TextButton(onClick = { controller.dismissGameOverDialog() }) { Text("Закрыть") }
                }
            }
        )
    }
}

@Composable
private fun ClockBar(label: String, ms: Long, active: Boolean) {
    val low = ms < 20_000L
    val bg = if (active) CbColors.Card else CbColors.Panel
    val timeColor = when {
        ms <= 0L || low -> CbColors.Danger
        active -> CbColors.Good
        else -> CbColors.TextPrimary
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(bg)
            .padding(horizontal = 12.dp, vertical = 5.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label,
            color = if (active) CbColors.TextPrimary else CbColors.TextMuted,
            fontSize = 12.sp,
            fontWeight = if (active) FontWeight.Bold else FontWeight.Normal
        )
        Text(
            formatClockMs(ms),
            color = timeColor,
            fontSize = 16.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace
        )
    }
}

private fun formatClockMs(ms: Long): String {
    if (ms <= 0L) return "00:00"
    if (ms < 20_000L) {
        val tenths = ((ms + 99L) / 100L).toInt()
        return String.format("%02d.%d", tenths / 10, tenths % 10)
    }
    val totalSec = (ms + 999L) / 1000L
    val mins = totalSec / 60L
    val secs = totalSec % 60L
    return String.format("%02d:%02d", mins, secs)
}

@Composable
private fun FriendLobbyPanel(
    controller: AppController,
    kind: TransportKind,
    onKindChange: (TransportKind) -> Unit,
    hostAsWhite: Boolean,
    onHostColor: (Boolean) -> Unit,
    chosenTc: TimeControlPreset,
    onTcChange: (TimeControlPreset) -> Unit,
    manualAddress: String,
    onManualAddress: (String) -> Unit,
    suggestedIps: List<String>,
    permNote: String,
    onHost: () -> Unit,
    onDiscover: () -> Unit,
    onJoin: (String) -> Unit,
    onMakeDiscoverable: () -> Unit,
    modifier: Modifier = Modifier
) {
    val peers = if (kind == TransportKind.WIFI) controller.discoveredWifiPeers else controller.discoveredBtPeers

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (k in TransportKind.entries) {
                FilterChip(selected = kind == k, onClick = { onKindChange(k) }, label = { Text(k.label) })
            }
        }
        if (permNote.isNotEmpty()) Text(permNote, color = CbColors.Warn, fontSize = 12.sp)

        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Text("Статус: ${controller.connStatus}", color = CbColors.TextPrimary, fontSize = 12.sp)
            if (kind == TransportKind.WIFI) {
                val ips = remember(controller.connState) { controller.wifiTransport.localIpv4Addresses().joinToString(", ").ifBlank { "нет Wi-Fi IP" } }
                Text("IP телефона: $ips", color = CbColors.TextMuted, fontSize = 11.sp)
            }
            if (controller.connState != ConnectionState.IDLE) {
                OutlinedButton(onClick = { controller.disconnectFriend() }) { Text("Отмена") }
            }
        }

        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text("Создать комнату", color = CbColors.TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                for (v in Variant.entries) {
                    FilterChip(selected = controller.variant == v, onClick = { controller.setVariantAndReset(v) }, label = { Text(v.displayName, fontSize = 11.sp) })
                }
                FilterChip(selected = hostAsWhite, onClick = { onHostColor(true) }, label = { Text("Белые", fontSize = 11.sp) })
                FilterChip(selected = !hostAsWhite, onClick = { onHostColor(false) }, label = { Text("Чёрные", fontSize = 11.sp) })
            }
            Row(
                modifier = Modifier.horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                for (tc in TimeControlPreset.entries) {
                    FilterChip(
                        selected = chosenTc == tc,
                        onClick = { onTcChange(tc) },
                        label = { Text(tc.label, fontSize = 11.sp) }
                    )
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onHost) { Text("Ждать друга") }
                if (kind == TransportKind.BLUETOOTH) {
                    OutlinedButton(onClick = onMakeDiscoverable) { Text("Видимость BT") }
                }
            }
        }

        Column(
            modifier = Modifier.fillMaxWidth().weight(1f).clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("Подключиться", color = CbColors.TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                OutlinedButton(onClick = onDiscover) { Text("Искать рядом", fontSize = 11.sp) }
            }
            if (kind == TransportKind.WIFI) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    OutlinedTextField(
                        value = manualAddress,
                        onValueChange = onManualAddress,
                        label = { Text("IP или IP:порт", fontSize = 10.sp) },
                        placeholder = { Text("например, IP друга", fontSize = 11.sp) },
                        singleLine = true,
                        modifier = Modifier.weight(1f)
                    )
                    Button(onClick = { onJoin(manualAddress) }) { Text("Войти") }
                }
                if (suggestedIps.isNotEmpty()) {
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        for (addr in suggestedIps) {
                            FilterChip(
                                selected = manualAddress == addr,
                                onClick = { onManualAddress(addr) },
                                label = { Text(addr, fontSize = 11.sp) }
                            )
                        }
                    }
                }
            }
            if (peers.isEmpty()) {
                Text(
                    if (kind == TransportKind.WIFI) "Нажмите «Искать рядом» на одной Wi-Fi сети / точке доступа или введите IP."
                    else "Нажмите «Искать рядом» для списка спаренных и ближайших BT-устройств.",
                    color = CbColors.TextMuted,
                    fontSize = 11.sp
                )
            } else {
                LazyColumn(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    items(peers) { ep ->
                        Row(
                            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(CbColors.Card).clickable { onJoin(ep.id) }.padding(9.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column {
                                Text(ep.label, color = CbColors.TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                                Text(ep.subtitle, color = CbColors.TextMuted, fontSize = 10.sp)
                            }
                            Text("Войти", color = CbColors.Accent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }
        }
    }
}
