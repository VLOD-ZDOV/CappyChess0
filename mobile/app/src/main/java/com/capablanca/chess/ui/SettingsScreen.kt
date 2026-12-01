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
            Text("Активно: ${controller.activeBackendText}", color = CbColors.Good, fontSize = 12.sp)
            Text(
                "Режим «Авто» определяет SoC (MediaTek NeuroPilot или Qualcomm QNN HTP) с безопасным откатом на NNAPI FP16 и CPU XNNPACK.",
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
                onValueChange = { controller.loadNetwork(controller.selectedBackend, it.roundToInt()) },
                valueRange = 1f..8f,
                steps = 6
            )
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
                onValueChange = { controller.playNodes = (it / 50f).roundToInt() * 50 },
                valueRange = 50f..1600f
            )

            Text("Лимит узлов при свободном анализе: ${controller.analyzeMaxSims}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.analyzeMaxSims.toFloat(),
                onValueChange = { controller.analyzeMaxSims = (it / 200f).roundToInt() * 200 },
                valueRange = 400f..6000f
            )

            Text("Узлов/позиция при разборе партии: ${controller.reviewNodesPerPly}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.reviewNodesPerPly.toFloat(),
                onValueChange = { controller.reviewNodesPerPly = (it / 40f).roundToInt() * 40 },
                valueRange = 40f..600f
            )

            Text("c_puct: ${String.format("%.2f", controller.cpuct)}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.cpuct,
                onValueChange = { controller.cpuct = (it * 20f).roundToInt() / 20f },
                valueRange = 0.8f..3.5f
            )

            Text("Contempt (анти-ничья): ${String.format("%+.2f", controller.contempt)}", color = CbColors.TextPrimary, fontSize = 12.sp)
            Slider(
                value = controller.contempt,
                onValueChange = { controller.contempt = (it * 20f).roundToInt() / 20f },
                valueRange = -0.5f..0.5f
            )
        }

        // Behavior toggles
        Column(
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(CbColors.Panel).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable { controller.showHintsWhenPlaying = !controller.showHintsWhenPlaying }
            ) {
                Checkbox(checked = controller.showHintsWhenPlaying, onCheckedChange = { controller.showHintsWhenPlaying = it })
                Text("Показывать подсказки на своём ходу против сети", color = CbColors.TextPrimary, fontSize = 12.sp)
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth().clickable { controller.autoSavePlayedGames = !controller.autoSavePlayedGames }
            ) {
                Checkbox(checked = controller.autoSavePlayedGames, onCheckedChange = { controller.autoSavePlayedGames = it })
                Text("Автоматически сохранять завершённые партии в архив", color = CbColors.TextPrimary, fontSize = 12.sp)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { controller.mcts.clearTree() }) {
                    Text("Очистить кэш дерева")
                }
                Button(onClick = { controller.loadNetwork(controller.selectedBackend, controller.cpuThreads) }) {
                    Text("Перезагрузить сеть")
                }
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
