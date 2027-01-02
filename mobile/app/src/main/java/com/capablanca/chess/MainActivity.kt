package com.capablanca.chess

import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.GridOn
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.SportsEsports
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationDrawerItem
import androidx.compose.material3.NavigationDrawerItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.ClipboardManager
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.NativeClipboard
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.capablanca.chess.ui.AnalysisScreen
import com.capablanca.chess.ui.ArchiveScreen
import com.capablanca.chess.ui.BoardEditorScreen
import com.capablanca.chess.ui.CapablancaTheme
import com.capablanca.chess.ui.CbColors
import com.capablanca.chess.ui.GameReviewScreen
import com.capablanca.chess.ui.LocalPieceStyle
import com.capablanca.chess.ui.OpeningsScreen
import com.capablanca.chess.ui.PlayScreen
import com.capablanca.chess.ui.SettingsScreen
import kotlinx.coroutines.launch

private class SafeClipboardManager(
    private val delegate: ClipboardManager
) : ClipboardManager {
    override fun setText(annotatedString: AnnotatedString) {
        try {
            delegate.setText(annotatedString)
        } catch (_: Throwable) {
        }
    }

    override fun getText(): AnnotatedString? = try {
        delegate.getText()
    } catch (_: Throwable) {
        null
    }

    override fun hasText(): Boolean = try {
        delegate.hasText()
    } catch (_: Throwable) {
        false
    }

    override fun getClip(): ClipEntry? = try {
        delegate.getClip()
    } catch (_: Throwable) {
        null
    }

    override fun setClip(clipEntry: ClipEntry?) {
        try {
            delegate.setClip(clipEntry)
        } catch (_: Throwable) {
        }
    }

    override val nativeClipboard: NativeClipboard
        get() = delegate.nativeClipboard
}

class MainActivity : ComponentActivity() {
    private lateinit var controller: AppController

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        controller = AppController(applicationContext)

        setContent {
            val baseClipboard = LocalClipboardManager.current
            val safeClipboard = remember(baseClipboard) { SafeClipboardManager(baseClipboard) }
            CompositionLocalProvider(
                LocalClipboardManager provides safeClipboard,
                LocalPieceStyle provides controller.pieceStyle
            ) {
            CapablancaTheme {
                val drawerState = rememberDrawerState(DrawerValue.Closed)
                val uiScope = rememberCoroutineScope()
                var lastBackMs by remember { mutableLongStateOf(0L) }

                BackHandler(enabled = true) {
                    when {
                        drawerState.isOpen -> uiScope.launch { drawerState.close() }
                        controller.navigateBack() -> Unit
                        else -> {
                            val now = System.currentTimeMillis()
                            if (now - lastBackMs < 2000L) {
                                finish()
                            } else {
                                lastBackMs = now
                                Toast.makeText(
                                    this@MainActivity,
                                    "Нажмите «Назад» ещё раз для выхода",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    }
                }

                fun iconFor(sec: AppSection) = when (sec) {
                    AppSection.ANALYSIS -> Icons.Default.GridOn
                    AppSection.PLAY -> Icons.Default.SportsEsports
                    AppSection.GAME_REVIEW -> Icons.Default.Analytics
                    AppSection.BOARD_EDITOR -> Icons.Default.Edit
                    AppSection.ARCHIVE -> Icons.Default.Archive
                    AppSection.OPENINGS -> Icons.Default.AutoAwesome
                    AppSection.SETTINGS -> Icons.Default.Settings
                }

                ModalNavigationDrawer(
                    drawerState = drawerState,
                    drawerContent = {
                        ModalDrawerSheet(
                            drawerContainerColor = CbColors.Panel,
                            drawerContentColor = CbColors.TextPrimary,
                            modifier = Modifier.width(270.dp)
                        ) {
                            Spacer(Modifier.height(14.dp))
                            Text(
                                text = "Capablanca Chess",
                                color = CbColors.TextPrimary,
                                fontWeight = FontWeight.Bold,
                                fontSize = 18.sp,
                                modifier = Modifier.padding(horizontal = 20.dp, vertical = 6.dp)
                            )
                            Text(
                                text = controller.activeEngineSummary(),
                                color = CbColors.TextMuted,
                                fontSize = 11.sp,
                                modifier = Modifier.padding(horizontal = 20.dp, vertical = 2.dp)
                            )
                            Spacer(Modifier.height(8.dp))

                            val mainSections = listOf(
                                AppSection.ANALYSIS,
                                AppSection.PLAY,
                                AppSection.GAME_REVIEW,
                                AppSection.BOARD_EDITOR,
                                AppSection.ARCHIVE,
                                AppSection.OPENINGS
                            )
                            for (sec in mainSections) {
                                NavigationDrawerItem(
                                    selected = controller.currentSection == sec,
                                    onClick = {
                                        controller.navigateTo(sec)
                                        uiScope.launch { drawerState.close() }
                                    },
                                    icon = { Icon(iconFor(sec), contentDescription = null) },
                                    label = { Text(sec.title) },
                                    colors = NavigationDrawerItemDefaults.colors(
                                        selectedContainerColor = CbColors.Accent,
                                        selectedTextColor = Color.White,
                                        selectedIconColor = Color.White,
                                        unselectedTextColor = CbColors.TextPrimary,
                                        unselectedIconColor = CbColors.TextMuted
                                    ),
                                    modifier = Modifier.padding(NavigationDrawerItemDefaults.ItemPadding)
                                )
                            }

                            HorizontalDivider(
                                color = CbColors.Border,
                                modifier = Modifier.padding(vertical = 8.dp, horizontal = 16.dp)
                            )

                            NavigationDrawerItem(
                                selected = controller.currentSection == AppSection.SETTINGS,
                                onClick = {
                                    controller.navigateTo(AppSection.SETTINGS)
                                    uiScope.launch { drawerState.close() }
                                },
                                icon = { Icon(iconFor(AppSection.SETTINGS), contentDescription = null) },
                                label = { Text(AppSection.SETTINGS.title) },
                                colors = NavigationDrawerItemDefaults.colors(
                                    selectedContainerColor = CbColors.Accent,
                                    selectedTextColor = Color.White,
                                    selectedIconColor = Color.White,
                                    unselectedTextColor = CbColors.TextPrimary,
                                    unselectedIconColor = CbColors.TextMuted
                                ),
                                modifier = Modifier.padding(NavigationDrawerItemDefaults.ItemPadding)
                            )
                        }
                    }
                ) {
                    Scaffold(
                        containerColor = CbColors.Bg,
                        topBar = {
                            TopAppBar(
                                colors = TopAppBarDefaults.topAppBarColors(
                                    containerColor = CbColors.Panel,
                                    titleContentColor = CbColors.TextPrimary
                                ),
                                navigationIcon = {
                                    IconButton(onClick = { uiScope.launch { drawerState.open() } }) {
                                        Icon(Icons.Default.Menu, contentDescription = "Меню", tint = CbColors.TextPrimary)
                                    }
                                },
                                title = {
                                    Text(
                                        controller.currentSection.title,
                                        fontSize = 17.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            )
                        }
                    ) { padding ->
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(padding)
                        ) {
                            when (controller.currentSection) {
                                AppSection.ANALYSIS -> AnalysisScreen(controller)
                                AppSection.PLAY -> PlayScreen(controller)
                                AppSection.GAME_REVIEW -> GameReviewScreen(controller)
                                AppSection.BOARD_EDITOR -> BoardEditorScreen(controller)
                                AppSection.ARCHIVE -> ArchiveScreen(controller)
                                AppSection.OPENINGS -> OpeningsScreen(controller)
                                AppSection.SETTINGS -> SettingsScreen(controller)
                            }
                        }
                    }
                }
            }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::controller.isInitialized) {
            controller.release()
        }
    }
}
