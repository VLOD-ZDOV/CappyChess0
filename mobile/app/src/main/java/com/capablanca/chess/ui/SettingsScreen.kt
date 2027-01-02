package com.capablanca.chess.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.ActiveEngine
import com.capablanca.chess.AppController
import com.capablanca.chess.AppUpdater
import com.capablanca.chess.engine.ComputeBackend
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(controller: AppController) {
    val nnuePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) controller.importFsfNnue(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Piece style & board appearance card
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text("Фигуры на доске", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 15.sp)
            for (st in PieceStyle.entries) {
                Row(
                    modifier = Modifier.fillMaxWidth().clickable { controller.selectPieceStyle(st) },
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    RadioButton(
                        selected = controller.pieceStyle == st,
                        onClick = { controller.selectPieceStyle(st) }
                    )
                    Text(st.label, color = CbColors.TextPrimary, fontSize = 13.sp)
                }
            }
        }

        // Fairy-Stockfish 14 LB + NNUE card
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text("Fairy-Stockfish 14 LB + NNUE", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 15.sp)
            val fsfStateText = when {
                !controller.fsfAvailable -> "Бинарник FSF не найден в сборке"
                controller.fsfNnueInstalled -> "✓ Готов · NNUE установлена (работает в Капабланке и Готике)"
                else -> "✓ Готов (HCE) · скачайте NNUE (97 МБ) для максимальной силы"
            }
            Text(
                fsfStateText,
                color = if (controller.fsfAvailable && controller.fsfNnueInstalled) CbColors.Good else CbColors.Warn,
                fontSize = 12.sp
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                for (eng in ActiveEngine.entries) {
                    Row(
                        modifier = Modifier.weight(1f).clickable(enabled = eng == ActiveEngine.NEURAL_NET || controller.fsfAvailable) {
                            controller.selectActiveEngine(eng)
                        },
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = controller.activeEngine == eng,
                            enabled = eng == ActiveEngine.NEURAL_NET || controller.fsfAvailable,
                            onClick = { controller.selectActiveEngine(eng) }
                        )
                        Text(eng.label, color = CbColors.TextPrimary, fontSize = 13.sp)
                    }
                }
            }
            if (controller.fsfDownloadStatus.isNotEmpty()) {
                Text(controller.fsfDownloadStatus, color = CbColors.TextMuted, fontSize = 11.sp)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                Button(
                    enabled = !controller.fsfDownloading,
                    onClick = { controller.downloadFsfNnue() },
                    modifier = Modifier.weight(1f)
                ) {
                    Text(
                        if (controller.fsfNnueInstalled) "Проверить NNUE" else "Скачать NNUE (97 МБ)",
                        fontSize = 11.sp
                    )
                }
                OutlinedButton(
                    enabled = !controller.fsfDownloading,
                    onClick = { nnuePicker.launch(arrayOf("*/*")) },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Файл .nnue…", fontSize = 11.sp)
                }
            }
            if (controller.fsfNnueInstalled) {
                OutlinedButton(
                    enabled = !controller.fsfDownloading,
                    onClick = { controller.removeFsfNnue() },
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text("Удалить NNUE (перейти на HCE)", fontSize = 11.sp)
                }
            }

            Text("Потоки Stockfish: ${controller.fsfThreads}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfThreads.toFloat(),
                onValueChange = { controller.fsfThreads = it.roundToInt() },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = 1f..6f,
                steps = 4
            )
            Text("Hash Stockfish: ${controller.fsfHashMb} МБ", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfHashMb.toFloat(),
                onValueChange = { controller.fsfHashMb = (it / 16f).roundToInt() * 16 },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = 16f..256f
            )
            Text("Линий анализа (MultiPV): ${controller.fsfMultiPv}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfMultiPv.toFloat(),
                onValueChange = { controller.fsfMultiPv = it.roundToInt() },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = 1f..6f,
                steps = 4
            )
            Text("Время хода в игре: ${controller.fsfMoveTimeMs} мс", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfMoveTimeMs.toFloat(),
                onValueChange = { controller.fsfMoveTimeMs = (it / 100f).roundToInt() * 100 },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = 100f..5000f
            )
            Text("Время на позицию при разборе партии: ${controller.fsfReviewTimeMs} мс", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfReviewTimeMs.toFloat(),
                onValueChange = { controller.fsfReviewTimeMs = (it / 40f).roundToInt() * 40 },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = 80f..1200f
            )
            Text("Skill Level в игре: ${controller.fsfSkillLevel}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.fsfSkillLevel.toFloat(),
                onValueChange = { controller.fsfSkillLevel = it.roundToInt() },
                onValueChangeFinished = { controller.saveFsfPrefs() },
                valueRange = -20f..20f
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable {
                    controller.fsfLimitElo = !controller.fsfLimitElo
                    controller.saveFsfPrefs()
                }
            ) {
                Checkbox(
                    checked = controller.fsfLimitElo,
                    onCheckedChange = {
                        controller.fsfLimitElo = it
                        controller.saveFsfPrefs()
                    }
                )
                Text("Ограничить силу по Elo (${controller.fsfElo})", color = CbColors.TextPrimary, fontSize = 12.sp)
            }
            if (controller.fsfLimitElo) {
                Slider(
                    value = controller.fsfElo.toFloat(),
                    onValueChange = { controller.fsfElo = (it / 50f).roundToInt() * 50 },
                    onValueChangeFinished = { controller.saveFsfPrefs() },
                    valueRange = 500f..2850f
                )
            }
        }
        // Compute backend card
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text("Вычисления (NeuroPilot / QNN / NNAPI / CPU)", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 15.sp)
            Text(
                "Активно: ${controller.activeBackendText}",
                color = if (controller.netReady) CbColors.Good else CbColors.Warn,
                fontSize = 12.sp
            )
            Text(
                "Режим «Авто» выбирает NPU чипа (MediaTek NeuroPilot или Qualcomm QNN) с откатом на NNAPI FP16 и CPU. После первого запуска граф NPU кешируется на диск для быстрого старта.",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            for (b in ComputeBackend.entries) {
                Row(
                    modifier = Modifier.fillMaxWidth().clickable {
                        controller.loadNetwork(b, controller.cpuThreads)
                    },
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    RadioButton(
                        selected = controller.selectedBackend == b,
                        onClick = { controller.loadNetwork(b, controller.cpuThreads) }
                    )
                    Text(b.label, color = CbColors.TextPrimary, fontSize = 13.sp)
                }
            }

            Text("Потоки CPU: ${controller.cpuThreads}", color = CbColors.TextPrimary, fontSize = 13.sp)
            Slider(
                value = controller.cpuThreads.toFloat(),
                onValueChange = { controller.setCpuThreadsPreview(it.roundToInt()) },
                onValueChangeFinished = {
                    controller.loadNetwork(controller.selectedBackend, controller.cpuThreads)
                },
                valueRange = 1f..8f,
                steps = 6
            )
            Text(
                "Сколько потоков выделять для CPU-слоёв и XNNPACK (обычно 4 оптимально по нагреву и батарее).",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            val cacheStatus = remember(controller.activeBackendText, controller.netReady) {
                controller.evaluator.epCacheStatus()
            }
            Text("Кеш NPU: $cacheStatus", color = CbColors.TextMuted, fontSize = 11.sp)
        }

        // Search & review card
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text("Параметры поиска MCTS", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 15.sp)

            Text("Узлов на ход сети в игре: ${controller.playNodes}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.playNodes.toFloat(),
                onValueChange = { controller.playNodes = AppController.snapPlayNodes(it) },
                valueRange = 1f..1600f
            )
            Text(
                "1 узел — для новичков · 50 — уже очень сильно · 400 — стандарт · 800+ — максимум.",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            Text(
                String.format("Мягкость игры (температура): %.2f", controller.playTemp),
                color = CbColors.TextPrimary,
                fontSize = 12.sp
            )
            Slider(
                value = controller.playTemp,
                onValueChange = { controller.playTemp = (it * 20f).roundToInt() / 20f },
                valueRange = 0f..1.5f
            )
            Text(
                "0.00 — всегда сильнейший ход · 0.6–1.2 — иногда выбирает неточные ходы для игры на равных.",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            Text("Лимит узлов при свободном анализе: ${controller.analyzeMaxSims}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.analyzeMaxSims.toFloat(),
                onValueChange = { controller.analyzeMaxSims = (it / 200f).roundToInt() * 200 },
                valueRange = 400f..6000f
            )
            Text(
                "Автостоп расчёта на вкладке «Анализ», чтобы телефон не грелся бесконечно.",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            Text("Узлов/позиция при разборе партии: ${controller.reviewNodesPerPly}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.reviewNodesPerPly.toFloat(),
                onValueChange = { controller.reviewNodesPerPly = (it / 40f).roundToInt() * 40 },
                valueRange = 40f..600f
            )
            Text(
                "Глубина оценки каждого хода на вкладке «Анализировать партию» (больше — точнее, но дольше).",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            Text("c_puct (ширина перебора): ${String.format("%.2f", controller.cpuct)}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.cpuct,
                onValueChange = { controller.cpuct = (it * 20f).roundToInt() / 20f },
                valueRange = 0.8f..3.5f
            )
            Text(
                "Выше (~2.2) — смотрит больше редких ходов; ниже (~1.2) — копает глубже 1–2 главных варианта (по умолчанию 1.75).",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )

            Text("Contempt (анти-ничья): ${String.format("%+.2f", controller.contempt)}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.contempt,
                onValueChange = { controller.contempt = (it * 20f).roundToInt() / 20f },
                valueRange = -0.5f..0.5f
            )
            Text(
                "Плюс (>0) заставляет сеть избегать ничьих и играть острее; 0 — нейтральная объективная оценка.",
                color = CbColors.TextMuted,
                fontSize = 11.sp
            )
        }

        // Behavior toggles
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable { controller.showHintsWhenPlaying = !controller.showHintsWhenPlaying }
            ) {
                Checkbox(checked = controller.showHintsWhenPlaying, onCheckedChange = { controller.showHintsWhenPlaying = it })
                Column {
                    Text("Показывать подсказки на своём ходу против сети", color = CbColors.TextPrimary, fontSize = 12.sp)
                    Text("Рисует стрелки сильных ходов в режиме «Играть».", color = CbColors.TextMuted, fontSize = 10.sp)
                }
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable { controller.autoSavePlayedGames = !controller.autoSavePlayedGames }
            ) {
                Checkbox(checked = controller.autoSavePlayedGames, onCheckedChange = { controller.autoSavePlayedGames = it })
                Column {
                    Text("Автоматически сохранять завершённые партии в архив", color = CbColors.TextPrimary, fontSize = 12.sp)
                    Text("После мата, пата или сдачи партия сразу попадёт в «Архив игр».", color = CbColors.TextMuted, fontSize = 10.sp)
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(onClick = { controller.mcts.clearTree() }, modifier = Modifier.weight(1f)) {
                    Text("Очистить дерево", fontSize = 11.sp)
                }
                OutlinedButton(onClick = { controller.clearNpuCacheAndReload() }, modifier = Modifier.weight(1f)) {
                    Text("Сбросить кеш NPU", fontSize = 11.sp)
                }
            }
            Button(
                onClick = { controller.loadNetwork(controller.selectedBackend, controller.cpuThreads) },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Перезагрузить сеть")
            }
        }

        // App update card
        val context = LocalContext.current
        val scope = rememberCoroutineScope()
        var updateStatus by remember { mutableStateOf("") }
        var updating by remember { mutableStateOf(false) }
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text("Обновление приложения", color = CbColors.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 15.sp)
            if (updateStatus.isNotEmpty()) {
                Text(updateStatus, color = CbColors.TextMuted, fontSize = 12.sp)
            }
            Button(
                enabled = !updating,
                onClick = {
                    updating = true
                    scope.launch {
                        AppUpdater.downloadAndInstallLatestApk(context) { updateStatus = it }
                        updating = false
                    }
                }
            ) {
                Text(if (updating) "Загрузка…" else "Обновить APK с GitHub")
            }
        }
    }
}
