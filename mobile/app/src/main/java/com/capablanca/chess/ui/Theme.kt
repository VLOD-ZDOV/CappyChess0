package com.capablanca.chess.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object CbColors {
    val Bg = Color(0xFF1A1C1E)
    val Panel = Color(0xFF232629)
    val Card = Color(0xFF2B2F33)
    val Border = Color(0xFF3A3F45)
    val TextPrimary = Color(0xFFECEFF4)
    val TextMuted = Color(0xFF9AA3AE)
    val Accent = Color(0xFF4F8CC9)
    val Danger = Color(0xFFCC544A)
    val Good = Color(0xFF5FB865)
    val Warn = Color(0xFFE3A83B)
    val LightSq = Color(0xFFEEEED2)
    val DarkSq = Color(0xFF769656)
    val RankColors = listOf(
        Color(0xFF49B654),
        Color(0xFF4596E5),
        Color(0xFFE59735),
        Color(0xFFA66CE0),
        Color(0xFF4BC4BE)
    )
}

private val DarkScheme = darkColorScheme(
    primary = CbColors.Accent,
    secondary = CbColors.Good,
    background = CbColors.Bg,
    surface = CbColors.Panel,
    surfaceVariant = CbColors.Card,
    onPrimary = Color.White,
    onBackground = CbColors.TextPrimary,
    onSurface = CbColors.TextPrimary,
    onSurfaceVariant = CbColors.TextMuted,
    error = CbColors.Danger
)

@Composable
fun CapablancaTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = DarkScheme,
        content = content
    )
}
