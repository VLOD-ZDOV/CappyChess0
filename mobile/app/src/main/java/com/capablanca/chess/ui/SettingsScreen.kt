package com.capablanca.chess.ui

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
import com.capablanca.chess.AppController
import com.capablanca.chess.AppUpdater
import com.capablanca.chess.engine.ComputeBackend
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(controller: AppController) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CbColors.Bg)
            .verticalScroll(rememberScrollState())
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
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
