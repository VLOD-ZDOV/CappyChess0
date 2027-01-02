package com.capablanca.chess

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.capablanca.chess.archive.GameArchiveRepository
import com.capablanca.chess.archive.SavedGame
import com.capablanca.chess.engine.BookMove
import com.capablanca.chess.engine.ComputeBackend
import com.capablanca.chess.engine.FairyStockfishEngine
import com.capablanca.chess.engine.FsfOptions
import com.capablanca.chess.engine.MctsController
import com.capablanca.chess.engine.NativeEngine
import com.capablanca.chess.engine.OnnxEvaluator
import com.capablanca.chess.engine.OpeningBookManager
import com.capablanca.chess.engine.PieceOnBoard
import com.capablanca.chess.engine.PlyReview
import com.capablanca.chess.engine.PositionState
import com.capablanca.chess.engine.SearchSnapshot
import com.capablanca.chess.engine.Variant
import com.capablanca.chess.ui.PieceStyle
import com.capablanca.chess.multiplayer.BluetoothTransport
import com.capablanca.chess.multiplayer.ConnectionState
import com.capablanca.chess.multiplayer.NetMessage
import com.capablanca.chess.multiplayer.PeerEndpoint
import com.capablanca.chess.multiplayer.WifiLanTransport
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.UUID
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.random.Random

enum class AppSection(val title: String) {
    ANALYSIS("Анализ"),
    PLAY("Играть"),
    GAME_REVIEW("Анализировать партию"),
    BOARD_EDITOR("Редактор доски"),
    ARCHIVE("Архив игр"),
    OPENINGS("Дебюты и теория"),
    SETTINGS("Настройки")
}

enum class PlayMode(val label: String) {
    ANALYZE("Анализ"),
    PLAY_WHITE("За белых"),
    PLAY_BLACK("За чёрных"),
    FRIEND("С другом")
}

enum class ActiveEngine(val label: String) {
    NEURAL_NET("Нейросеть"),
    STOCKFISH("Stockfish")
}

enum class TransportKind(val label: String) {
    WIFI("Wi-Fi / Точка"),
    BLUETOOTH("Bluetooth")
}

enum class TimeControlPreset(val label: String, val baseSec: Int, val incSec: Int) {
    UNLIMITED("Без времени", 0, 0),
    BULLET_1_0("1", 60, 0),
    BULLET_1_1("1+1", 60, 1),
    BULLET_2_1("2+1", 120, 1),
    BLITZ_3_0("3", 180, 0),
    BLITZ_3_2("3+2", 180, 2),
    BLITZ_5_0("5", 300, 0),
    RAPID_10_0("10", 600, 0),
    RAPID_10_5("10+5", 600, 5),
    RAPID_15_10("15+10", 900, 10);

    val isTimed: Boolean get() = baseSec > 0
    val baseMs: Long get() = baseSec * 1000L
    val incMs: Long get() = incSec * 1000L

    companion object {
        fun fromSeconds(baseSec: Int, incSec: Int): TimeControlPreset =
            entries.firstOrNull { it.baseSec == baseSec && it.incSec == incSec } ?: UNLIMITED
    }
}

class AppController(private val context: Context) {
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    val evaluator = OnnxEvaluator(context)
    val bookManager = OpeningBookManager(context)
    val archiveRepo = GameArchiveRepository(context)
    val mcts = MctsController(evaluator, scope)
    val fsf = FairyStockfishEngine(context, scope)
    private val prefs = context.getSharedPreferences("cb_prefs", Context.MODE_PRIVATE)

    val wifiTransport = WifiLanTransport(
        context = context,
        scope = scope,
        onState = { st, msg -> onTransportState(TransportKind.WIFI, st, msg) },
        onPeers = { list -> scope.launch { discoveredWifiPeers = list } },
        onMessage = { msg -> scope.launch { handleRemoteMessage(msg) } }
    )
    val btTransport = BluetoothTransport(
        context = context,
        scope = scope,
        onState = { st, msg -> onTransportState(TransportKind.BLUETOOTH, st, msg) },
        onPeers = { list -> scope.launch { discoveredBtPeers = list } },
        onMessage = { msg -> scope.launch { handleRemoteMessage(msg) } }
    )

    // Navigation & top-level state
    var currentSection by mutableStateOf(AppSection.ANALYSIS)
    var playInSetup by mutableStateOf(true)
    private val backStack = ArrayDeque<AppSection>()

    // Board & game state
    var variant by mutableStateOf(Variant.CAPABLANCA)
        private set
    var customStartFen by mutableStateOf("")
        private set
    var playMode by mutableStateOf(PlayMode.ANALYZE)
        private set
    var movesInt by mutableStateOf<List<Int>>(emptyList())
        private set
    var movesUci by mutableStateOf<List<String>>(emptyList())
        private set
    var moveMarks by mutableStateOf<List<String>>(emptyList())
        private set
    var cursorPly by mutableIntStateOf(0)
        private set
    var flipped by mutableStateOf(false)

    var pieces by mutableStateOf<List<PieceOnBoard>>(emptyList())
        private set
    var legalMoves by mutableStateOf(IntArray(0))
        private set
    var posState by mutableStateOf(PositionState(true, 0, false, false, -1, 0, 0f, 0f))
        private set
    var bookMoves by mutableStateOf<List<BookMove>>(emptyList())
        private set

    // Engine settings
    var activeEngine by mutableStateOf(ActiveEngine.NEURAL_NET)
        private set
    var pieceStyle by mutableStateOf(PieceStyle.MERIDA)
        private set
    var fsfAvailable by mutableStateOf(false)
        private set
    var fsfNnueInstalled by mutableStateOf(false)
        private set
    var fsfThreads by mutableIntStateOf(2)
    var fsfHashMb by mutableIntStateOf(64)
    var fsfMultiPv by mutableIntStateOf(4)
    var fsfMoveTimeMs by mutableIntStateOf(600)
    var fsfSkillLevel by mutableIntStateOf(20)
    var fsfLimitElo by mutableStateOf(false)
    var fsfElo by mutableIntStateOf(2000)
    var fsfReviewTimeMs by mutableIntStateOf(200)
    var fsfDownloading by mutableStateOf(false)
        private set
    var fsfDownloadStatus by mutableStateOf("")
        private set

    val activeEngineReady: Boolean
        get() = if (activeEngine == ActiveEngine.STOCKFISH) fsfAvailable else netReady

    var selectedBackend by mutableStateOf(ComputeBackend.AUTO)
        private set
    var activeBackendText by mutableStateOf("загрузка сети…")
        private set
    var netReady by mutableStateOf(false)
        private set
    var cpuThreads by mutableIntStateOf(4)
        private set
    var playNodes by mutableIntStateOf(400)
    var playTemp by mutableFloatStateOf(0f)
    var analyzeMaxSims by mutableIntStateOf(2400)
    var reviewNodesPerPly by mutableIntStateOf(160)
    var cpuct by mutableFloatStateOf(1.0f)
    var contempt by mutableFloatStateOf(0f)
    var showHintsWhenPlaying by mutableStateOf(false)
    var autoSavePlayedGames by mutableStateOf(true)

    var analyzing by mutableStateOf(false)
        private set
    var engineThinking by mutableStateOf(false)
        private set
    var aiThinkSims by mutableIntStateOf(0)
        private set
    var aiThinkNps by mutableIntStateOf(0)
        private set
    var currentSnapshot by mutableStateOf(SearchSnapshot())
        private set

    // Time control & chess clocks
    var timeControl by mutableStateOf(TimeControlPreset.UNLIMITED)
    var whiteClockMs by mutableLongStateOf(0L)
        private set
    var blackClockMs by mutableLongStateOf(0L)
        private set
    var clockRunning by mutableStateOf(false)
        private set
    var clockActiveSide by mutableIntStateOf(0)
        private set
    private var whiteRemainingBaseMs = 0L
    private var blackRemainingBaseMs = 0L
    private var clockTurnStartMs = 0L
    private var clockJob: Job? = null
    val evalsByPly = mutableStateMapOf<Int, Float>()
    val reviewsByPly = mutableStateMapOf<Int, PlyReview>()

    var reviewRunning by mutableStateOf(false)
        private set
    var reviewProgressText by mutableStateOf("")
        private set
    private var reviewJob: Job? = null

    var savedGames by mutableStateOf<List<SavedGame>>(emptyList())
        private set
    var statusMessage by mutableStateOf("Готово — нажмите «Анализ» или выберите режим")
        private set
    private var currentGameSavedId: String? = null

    var gameOutcomePgn by mutableStateOf<String?>(null)
        private set
    var gameOutcomeReason by mutableStateOf("")
        private set
    var showGameOverDialog by mutableStateOf(false)
        private set

    fun dismissGameOverDialog() {
        showGameOverDialog = false
    }

    private fun clearGameOutcome() {
        gameOutcomePgn = null
        gameOutcomeReason = ""
        showGameOverDialog = false
    }

    private fun markGameFinished(result: Int, reason: String, showDialog: Boolean = true) {
        gameOutcomePgn = when {
            result > 0 -> "1-0"
            result < 0 -> "0-1"
            else -> "½-½"
        }
        gameOutcomeReason = reason
        if (showDialog && currentSection == AppSection.PLAY) {
            showGameOverDialog = true
        }
    }

    // Multiplayer state
    var activeTransport by mutableStateOf(TransportKind.WIFI)
    var connState by mutableStateOf(ConnectionState.IDLE)
        private set
    var connStatus by mutableStateOf("Не подключено")
        private set
    var discoveredWifiPeers by mutableStateOf<List<PeerEndpoint>>(emptyList())
        private set
    var discoveredBtPeers by mutableStateOf<List<PeerEndpoint>>(emptyList())
        private set
    var localPlaysWhiteInMp by mutableStateOf(true)
    var remotePeerName by mutableStateOf("Друг")
        private set
    var pendingDrawOffer by mutableStateOf(false)
        private set
    var friendIsHost by mutableStateOf(true)
        private set
    private var activeNetTransport: TransportKind? = null

    val effectiveStartFen: String
        get() = customStartFen.ifBlank { variant.startFen }

    init {
        loadPrefs()
        fsfAvailable = fsf.binaryAvailable()
        fsfNnueInstalled = fsf.hasNnue()
        refreshPosition()
        loadNetwork(selectedBackend, cpuThreads)
        scope.launch {
            withContext(Dispatchers.IO) {
                bookManager.init()
                savedGames = archiveRepo.loadAll()
            }
            refreshBookOnly()
        }
    }

    private fun loadPrefs() {
        val engIdx = prefs.getInt("active_engine", 0)
        activeEngine = if (engIdx == 1 && fsf.binaryAvailable()) ActiveEngine.STOCKFISH else ActiveEngine.NEURAL_NET
        pieceStyle = if (prefs.getInt("piece_style", 0) == 1) PieceStyle.UNICODE else PieceStyle.MERIDA
        fsfThreads = prefs.getInt("fsf_threads", 2).coerceIn(1, 6)
        fsfHashMb = prefs.getInt("fsf_hash", 64).coerceIn(16, 256)
        fsfMultiPv = prefs.getInt("fsf_multipv", 4).coerceIn(1, 6)
        fsfMoveTimeMs = prefs.getInt("fsf_movetime", 600).coerceIn(100, 5000)
        fsfSkillLevel = prefs.getInt("fsf_skill", 20).coerceIn(-20, 20)
        fsfLimitElo = prefs.getBoolean("fsf_limit_elo", false)
        fsfElo = prefs.getInt("fsf_elo", 2000).coerceIn(500, 2850)
        fsfReviewTimeMs = prefs.getInt("fsf_review_ms", 200).coerceIn(80, 1500)
    }

    fun saveFsfPrefs() {
        prefs.edit()
            .putInt("active_engine", if (activeEngine == ActiveEngine.STOCKFISH) 1 else 0)
            .putInt("piece_style", if (pieceStyle == PieceStyle.UNICODE) 1 else 0)
            .putInt("fsf_threads", fsfThreads)
            .putInt("fsf_hash", fsfHashMb)
            .putInt("fsf_multipv", fsfMultiPv)
            .putInt("fsf_movetime", fsfMoveTimeMs)
            .putInt("fsf_skill", fsfSkillLevel)
            .putBoolean("fsf_limit_elo", fsfLimitElo)
            .putInt("fsf_elo", fsfElo)
            .putInt("fsf_review_ms", fsfReviewTimeMs)
            .apply()
    }

    fun selectActiveEngine(eng: ActiveEngine) {
        if (eng == ActiveEngine.STOCKFISH && !fsfAvailable) {
            statusMessage = "Fairy-Stockfish недоступен в сборке"
            return
        }
        if (activeEngine == eng) return
        val wasAnalyzing = analyzing
        stopAllSearch()
        activeEngine = eng
        currentSnapshot = SearchSnapshot()
        saveFsfPrefs()
        statusMessage = if (eng == ActiveEngine.STOCKFISH) {
            if (fsfNnueInstalled) "Движок: Fairy-Stockfish 14 LB + NNUE"
            else "Движок: Fairy-Stockfish 14 LB (HCE — скачайте NNUE в Настройках)"
        } else {
            "Движок: Нейросеть ($activeBackendText)"
        }
        if (wasAnalyzing && currentSection == AppSection.ANALYSIS) startAnalysis()
    }

    fun selectPieceStyle(style: PieceStyle) {
        if (pieceStyle == style) return
        pieceStyle = style
        saveFsfPrefs()
    }

    fun currentFsfOptions(): FsfOptions = FsfOptions(
        threads = fsfThreads,
        hashMb = fsfHashMb,
        multipv = fsfMultiPv,
        skillLevel = fsfSkillLevel,
        limitStrength = fsfLimitElo,
        uciElo = fsfElo
    )

    fun downloadFsfNnue() {
        if (fsfDownloading) return
        fsfDownloading = true
        fsfDownloadStatus = "Подготовка загрузки NNUE…"
        scope.launch {
            val res = fsf.downloadNnue { msg ->
                scope.launch { fsfDownloadStatus = msg }
            }
            fsfDownloading = false
            res.onSuccess {
                fsfNnueInstalled = fsf.hasNnue()
                fsfDownloadStatus = "✓ NNUE установлена (${it.length() / 1048576} МБ)"
                statusMessage = "Fairy-Stockfish NNUE готова!"
            }.onFailure { err ->
                fsfDownloadStatus = "Ошибка: ${err.message ?: "не удалось скачать"}"
            }
        }
    }

    fun importFsfNnue(uri: Uri) {
        if (fsfDownloading) return
        fsfDownloading = true
        fsfDownloadStatus = "Импортирую NNUE…"
        scope.launch {
            val res = fsf.importNnueFromUri(uri) { msg ->
                scope.launch { fsfDownloadStatus = msg }
            }
            fsfDownloading = false
            res.onSuccess {
                fsfNnueInstalled = fsf.hasNnue()
                fsfDownloadStatus = "✓ NNUE импортирована (${it.length() / 1048576} МБ)"
                statusMessage = "Fairy-Stockfish NNUE готова!"
            }.onFailure { err ->
                fsfDownloadStatus = "Ошибка: ${err.message ?: "не удалось импортировать"}"
            }
        }
    }

    fun removeFsfNnue() {
        if (fsfDownloading) return
        fsf.deleteNnue()
        fsfNnueInstalled = fsf.hasNnue()
        fsfDownloadStatus = "Файл NNUE удалён (FSF использует HCE)"
    }

    fun activeEngineSummary(): String {
        return if (activeEngine == ActiveEngine.STOCKFISH) {
            val nn = if (fsfNnueInstalled) "NNUE" else "HCE"
            "Stockfish ($nn)"
        } else {
            activeBackendText
        }
    }

    fun setCpuThreadsPreview(threads: Int) {
        cpuThreads = threads.coerceIn(1, 8)
    }

    fun clearNpuCacheAndReload() {
        evaluator.clearEpCache()
        loadNetwork(selectedBackend, cpuThreads)
    }

    fun loadNetwork(backend: ComputeBackend, threads: Int = cpuThreads) {
        selectedBackend = backend
        cpuThreads = threads.coerceIn(1, 8)
        mcts.stop()
        analyzing = false
        netReady = false
        activeBackendText = "загрузка ${backend.label}…"
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                evaluator.ensureLoaded(backend, cpuThreads) { msg ->
                    scope.launch { activeBackendText = msg }
                }
            }
            res.onSuccess { desc ->
                netReady = true
                activeBackendText = desc
                statusMessage = "Сеть готова ($desc). Нажмите «Анализ» для расчёта"
                maybeTriggerTurnAction()
            }.onFailure { err ->
                netReady = false
                activeBackendText = "ошибка: ${err.message ?: "unknown"}"
                statusMessage = "Ошибка сети: ${err.message}"
            }
        }
    }

    fun setVariantAndReset(v: Variant) {
        variant = v
        customStartFen = ""
        newGame()
    }

    fun startFromCustomFen(fen: String, mode: PlayMode, section: AppSection) {
        if (!NativeEngine.validateFen(fen)) {
            statusMessage = "Некорректный FEN (нужны оба короля и верная разметка 10×8)"
            return
        }
        stopAllSearch()
        customStartFen = fen
        movesInt = emptyList()
        movesUci = emptyList()
        moveMarks = emptyList()
        cursorPly = 0
        currentSnapshot = SearchSnapshot()
        evalsByPly.clear()
        reviewsByPly.clear()
        currentGameSavedId = null
        clearGameOutcome()
        playMode = mode
        if (mode == PlayMode.PLAY_BLACK) flipped = true
        else if (mode == PlayMode.PLAY_WHITE) flipped = false
        resetClocks()
        mcts.clearTree()
        refreshPosition()
        pushHistory(currentSection)
        if (section == AppSection.PLAY) playInSetup = false
        currentSection = section
        maybeTriggerTurnAction()
    }

    fun openOpeningLine(ucis: List<String>, targetSection: AppSection = AppSection.ANALYSIS) {
        stopAllSearch()
        customStartFen = ""
        val ints = mutableListOf<Int>()
        val validUcis = mutableListOf<String>()
        val marks = mutableListOf<String>()
        val fen = effectiveStartFen
        for (u in ucis) {
            val arr = ints.toIntArray()
            val mv = NativeEngine.parseUci(arr, fen, u)
            if (mv == 0) break
            marks.add(NativeEngine.moveCheckMark(arr, fen, mv))
            ints.add(mv)
            validUcis.add(u)
        }
        playMode = PlayMode.ANALYZE
        movesInt = ints
        movesUci = validUcis
        moveMarks = marks
        cursorPly = ints.size
        evalsByPly.clear()
        reviewsByPly.clear()
        currentSnapshot = SearchSnapshot()
        currentGameSavedId = null
        clearGameOutcome()
        mcts.clearTree()
        refreshPosition()
        currentSection = targetSection
        statusMessage = "Открыт вариант (${ints.size} полуходов)"
    }

    private fun pushHistory(from: AppSection) {
        if (backStack.lastOrNull() != from) {
            if (backStack.size >= 20) backStack.removeFirst()
            backStack.addLast(from)
        }
    }

    fun hasResumablePlayGame(): Boolean =
        movesInt.isNotEmpty() && !posState.isOver && gameOutcomePgn == null &&
            (playMode == PlayMode.PLAY_WHITE || playMode == PlayMode.PLAY_BLACK ||
                (playMode == PlayMode.FRIEND && connState == ConnectionState.CONNECTED))

    fun openPlaySetup() {
        stopAllSearch()
        pauseClocks()
        playInSetup = true
        if (currentSection != AppSection.PLAY) pushHistory(currentSection)
        currentSection = AppSection.PLAY
    }

    fun resumeActivePlayGame() {
        playInSetup = false
        if (currentSection != AppSection.PLAY) pushHistory(currentSection)
        currentSection = AppSection.PLAY
        maybeTriggerTurnAction()
    }

    fun startPlayVsAi(
        asWhite: Boolean,
        v: Variant = variant,
        tc: TimeControlPreset = timeControl
    ) {
        if (variant != v || customStartFen.isNotEmpty()) {
            variant = v
            customStartFen = ""
        }
        timeControl = tc
        playMode = if (asWhite) PlayMode.PLAY_WHITE else PlayMode.PLAY_BLACK
        flipped = !asWhite
        playInSetup = false
        if (currentSection != AppSection.PLAY) pushHistory(currentSection)
        currentSection = AppSection.PLAY
        newGame(keepMode = true)
    }

    fun navigateTo(section: AppSection) {
        if (currentSection == section) return
        stopAllSearch()
        pauseClocks()
        pushHistory(currentSection)
        if (section == AppSection.ANALYSIS) {
            playMode = PlayMode.ANALYZE
        } else if (section == AppSection.PLAY && !hasResumablePlayGame()) {
            playInSetup = true
        }
        currentSection = section
        if (section == AppSection.PLAY && !playInSetup) maybeTriggerTurnAction()
    }

    fun navigateBack(): Boolean {
        if (showGameOverDialog) {
            dismissGameOverDialog()
            return true
        }
        if (currentSection == AppSection.PLAY && !playInSetup) {
            stopAllSearch()
            pauseClocks()
            playInSetup = true
            return true
        }
        if (backStack.isNotEmpty()) {
            val prev = backStack.removeLast()
            stopAllSearch()
            pauseClocks()
            if (prev == AppSection.ANALYSIS) playMode = PlayMode.ANALYZE
            currentSection = prev
            return true
        }
        if (currentSection != AppSection.ANALYSIS) {
            stopAllSearch()
            pauseClocks()
            playMode = PlayMode.ANALYZE
            currentSection = AppSection.ANALYSIS
            return true
        }
        return false
    }

    fun switchToAnalyzeMode() {
        stopAllSearch()
        pauseClocks()
        playMode = PlayMode.ANALYZE
        currentSection = AppSection.ANALYSIS
    }

    fun newGame(keepMode: Boolean = true) {
        stopAllSearch()
        movesInt = emptyList()
        movesUci = emptyList()
        moveMarks = emptyList()
        cursorPly = 0
        currentSnapshot = SearchSnapshot()
        evalsByPly.clear()
        reviewsByPly.clear()
        currentGameSavedId = null
        pendingDrawOffer = false
        clearGameOutcome()
        resetClocks()
        mcts.clearTree()
        if (!keepMode) playMode = PlayMode.ANALYZE
        refreshPosition()
        maybeTriggerTurnAction()
    }

    fun loadSavedGame(game: SavedGame, targetSection: AppSection = AppSection.ANALYSIS) {
        stopAllSearch()
        variant = if (game.variantId == Variant.GOTHIC.id) Variant.GOTHIC else Variant.CAPABLANCA
        customStartFen = game.startFen
        playMode = PlayMode.ANALYZE
        val fen = effectiveStartFen
        val builtMarks = ArrayList<String>(game.movesInt.size)
        val prefix = ArrayList<Int>(game.movesInt.size)
        for (mv in game.movesInt) {
            builtMarks.add(NativeEngine.moveCheckMark(prefix.toIntArray(), fen, mv))
            prefix.add(mv)
        }
        movesInt = game.movesInt
        movesUci = if (game.movesUci.size == game.movesInt.size) {
            game.movesUci
        } else {
            game.movesInt.map { NativeEngine.moveUci(it) }
        }
        moveMarks = builtMarks
        cursorPly = movesInt.size
        evalsByPly.clear()
        reviewsByPly.clear()
        currentSnapshot = SearchSnapshot()
        currentGameSavedId = game.id
        gameOutcomePgn = game.resultPgn.ifBlank { null }
        gameOutcomeReason = game.termText
        showGameOverDialog = false
        mcts.clearTree()
        refreshPosition()
        currentSection = targetSection
        statusMessage = "Загружена партия: ${game.whiteName} — ${game.blackName}"
    }

    fun importMovesText(text: String, targetSection: AppSection = AppSection.GAME_REVIEW): Boolean {
        val tokens = text.replace(Regex("\\{[^}]*\\}"), " ")
            .split(Regex("\\s+"))
            .map { it.trim().trimEnd('.').substringAfterLast('.').lowercase() }
            .filter { it.matches(Regex("^[a-j][1-8][a-j][1-8][nbrqac]?$")) }
        if (tokens.isEmpty()) {
            statusMessage = "Не найдено UCI-ходов (пример: e2e4 e7e5)"
            return false
        }
        stopAllSearch()
        customStartFen = ""
        val fen = effectiveStartFen
        val ints = mutableListOf<Int>()
        val ucis = mutableListOf<String>()
        val marks = mutableListOf<String>()
        for (t in tokens) {
            val arr = ints.toIntArray()
            val mv = NativeEngine.parseUci(arr, fen, t)
            if (mv == 0) break
            marks.add(NativeEngine.moveCheckMark(arr, fen, mv))
            ints.add(mv)
            ucis.add(t)
        }
        if (ints.isEmpty()) {
            statusMessage = "Ходы не подходят для ${variant.displayName}"
            return false
        }
        playMode = PlayMode.ANALYZE
        movesInt = ints
        movesUci = ucis
        moveMarks = marks
        cursorPly = ints.size
        evalsByPly.clear()
        reviewsByPly.clear()
        currentGameSavedId = null
        clearGameOutcome()
        mcts.clearTree()
        refreshPosition()
        currentSection = targetSection
        statusMessage = "Импортировано ${ints.size} полуходов"
        return true
    }

    fun seekPly(ply: Int) {
        val target = ply.coerceIn(0, movesInt.size)
        if (target == cursorPly) return
        val wasAnalyzing = analyzing
        stopAllSearch()
        cursorPly = target
        currentSnapshot = SearchSnapshot()
        refreshPosition()
        if (wasAnalyzing && currentSection == AppSection.ANALYSIS) startAnalysis()
    }

    fun playMove(
        moveInt: Int,
        fromRemote: Boolean = false,
        remoteWhiteMs: Long = -1L,
        remoteBlackMs: Long = -1L
    ) {
        if (!legalMoves.contains(moveInt)) return
        if (gameOutcomePgn != null) return
        if (!fromRemote && playMode == PlayMode.FRIEND && !isLocalHumanTurn()) return
        val wasAnalyzing = analyzing
        stopAllSearch()

        val moverSide = posState.side
        val inTimedGame = timeControl.isTimed && playMode != PlayMode.ANALYZE && cursorPly == movesInt.size
        if (inTimedGame) {
            if (fromRemote && remoteWhiteMs >= 0L && remoteBlackMs >= 0L) {
                clockJob?.cancel()
                clockJob = null
                clockRunning = false
                whiteRemainingBaseMs = remoteWhiteMs
                blackRemainingBaseMs = remoteBlackMs
                whiteClockMs = remoteWhiteMs
                blackClockMs = remoteBlackMs
            } else {
                val elapsed = if (clockRunning && clockActiveSide == moverSide) {
                    (SystemClock.elapsedRealtime() - clockTurnStartMs).coerceAtLeast(0L)
                } else {
                    0L
                }
                clockJob?.cancel()
                clockJob = null
                clockRunning = false
                if (moverSide == 0) {
                    whiteRemainingBaseMs -= elapsed
                    if (whiteRemainingBaseMs <= 0L) {
                        handleFlagTimeout(loserWhite = true, sendRemote = !fromRemote && playMode == PlayMode.FRIEND)
                        return
                    }
                    if (movesInt.isNotEmpty() || elapsed > 0L) whiteRemainingBaseMs += timeControl.incMs
                    whiteClockMs = whiteRemainingBaseMs
                } else {
                    blackRemainingBaseMs -= elapsed
                    if (blackRemainingBaseMs <= 0L) {
                        handleFlagTimeout(loserWhite = false, sendRemote = !fromRemote && playMode == PlayMode.FRIEND)
                        return
                    }
                    if (movesInt.isNotEmpty() || elapsed > 0L) blackRemainingBaseMs += timeControl.incMs
                    blackClockMs = blackRemainingBaseMs
                }
            }
        }

        val truncatedInt = movesInt.take(cursorPly).toMutableList()
        val truncatedUci = movesUci.take(cursorPly).toMutableList()
        val truncatedMarks = moveMarks.take(cursorPly).toMutableList()

        evalsByPly.keys.filter { it > cursorPly }.forEach {
            evalsByPly.remove(it)
            reviewsByPly.remove(it)
        }

        val prefixArr = truncatedInt.toIntArray()
        val fen = effectiveStartFen
        val mark = NativeEngine.moveCheckMark(prefixArr, fen, moveInt)
        val uci = NativeEngine.moveUci(moveInt)
        truncatedInt.add(moveInt)
        truncatedUci.add(uci)
        truncatedMarks.add(mark)

        movesInt = truncatedInt
        movesUci = truncatedUci
        moveMarks = truncatedMarks
        cursorPly = truncatedInt.size
        currentSnapshot = SearchSnapshot()
        pendingDrawOffer = false

        refreshPosition()

        if (!fromRemote && playMode == PlayMode.FRIEND && connState == ConnectionState.CONNECTED) {
            currentTransport()?.send(
                NetMessage.Move(
                    uci = uci,
                    whiteMs = if (timeControl.isTimed) whiteRemainingBaseMs else -1L,
                    blackMs = if (timeControl.isTimed) blackRemainingBaseMs else -1L
                )
            )
        }

        if (posState.isOver) {
            stopClocks()
            val reason = drawOrMateReason()
            val resInt = posState.result.toInt()
            markGameFinished(resInt, reason)
            if (autoSavePlayedGames) {
                autoSaveFinishedGame(
                    result = resInt,
                    termText = reason
                )
            }
        } else {
            if (wasAnalyzing && playMode == PlayMode.ANALYZE && currentSection == AppSection.ANALYSIS) {
                startAnalysis()
            } else {
                maybeTriggerTurnAction()
            }
        }
    }

    fun resignCurrentGame() {
        if (movesInt.isEmpty()) return
        stopAllSearch()
        stopClocks()
        val loserSide = when (playMode) {
            PlayMode.PLAY_WHITE -> 0
            PlayMode.PLAY_BLACK -> 1
            PlayMode.FRIEND -> if (localPlaysWhiteInMp) 0 else 1
            PlayMode.ANALYZE -> posState.side
        }
        val res = if (loserSide == 0) -1 else 1
        if (playMode == PlayMode.FRIEND && connState == ConnectionState.CONNECTED) {
            currentTransport()?.send(NetMessage.Resign)
        }
        markGameFinished(res, "сдача")
        autoSaveFinishedGame(result = res, termText = "сдача", force = true)
        statusMessage = if (res > 0) "Партия завершена: 1-0 (сдача)" else "Партия завершена: 0-1 (сдача)"
    }

    fun isBoardInteractive(): Boolean {
        if (reviewRunning) return false
        if (currentSection == AppSection.ANALYSIS) return !posState.isOver
        if (posState.isOver || gameOutcomePgn != null) return false
        return when (playMode) {
            PlayMode.ANALYZE -> true
            PlayMode.PLAY_WHITE -> cursorPly == movesInt.size && posState.side == 0 && !engineThinking
            PlayMode.PLAY_BLACK -> cursorPly == movesInt.size && posState.side == 1 && !engineThinking
            PlayMode.FRIEND -> cursorPly == movesInt.size && isLocalHumanTurn() && connState == ConnectionState.CONNECTED
        }
    }

    fun isLocalHumanTurn(): Boolean {
        val side = posState.side
        return if (localPlaysWhiteInMp) side == 0 else side == 1
    }

    fun shouldShowEngineHints(): Boolean {
        if (currentSection == AppSection.GAME_REVIEW || currentSection == AppSection.ANALYSIS) return true
        if (playMode == PlayMode.FRIEND) return false
        return showHintsWhenPlaying
    }

    fun toggleAnalysis() {
        if (analyzing) stopAllSearch() else startAnalysis()
    }

    fun startAnalysis() {
        if (!activeEngineReady || reviewRunning) return
        stopAllSearch()
        analyzing = true
        val prefix = movesInt.take(cursorPly).toIntArray()
        val fen = effectiveStartFen
        val targetPly = cursorPly
        if (activeEngine == ActiveEngine.STOCKFISH) {
            val isGothic = customStartFen.isBlank() && variant == Variant.GOTHIC
            fsf.startAnalysis(
                moves = prefix,
                startFen = fen,
                isGothic = isGothic,
                opts = currentFsfOptions(),
                maxTimeMs = 0L,
                onSnapshot = { snap ->
                    scope.launch {
                        if (cursorPly == targetPly) {
                            currentSnapshot = snap
                            if (snap.nodes > 0L || snap.gameOver) {
                                evalsByPly[targetPly] = MctsController.snapshotWhitePct(snap)
                            }
                            if (snap.finished) analyzing = false
                        }
                    }
                },
                onError = { err ->
                    scope.launch {
                        analyzing = false
                        statusMessage = "Ошибка Stockfish: $err"
                    }
                }
            )
            return
        }
        mcts.startSearch(
            moves = prefix,
            startFen = fen,
            maxSims = analyzeMaxSims,
            batchSize = 8,
            cpuct = cpuct,
            contempt = contempt,
            onSnapshot = { snap ->
                scope.launch {
                    if (cursorPly == targetPly) {
                        currentSnapshot = snap
                        if (snap.sims > 0 || snap.gameOver) {
                            evalsByPly[targetPly] = MctsController.snapshotWhitePct(snap)
                        }
                        if (snap.finished) analyzing = false
                    }
                }
            },
            onError = { err ->
                scope.launch {
                    analyzing = false
                    statusMessage = "Ошибка анализа: $err"
                }
            }
        )
    }

    fun stopAllSearch() {
        mcts.stop()
        fsf.stop()
        analyzing = false
        engineThinking = false
        aiThinkSims = 0
        aiThinkNps = 0
        reviewJob?.cancel()
        reviewJob = null
        reviewRunning = false
    }

    private fun resetClocks() {
        clockJob?.cancel()
        clockJob = null
        clockRunning = false
        clockActiveSide = 0
        whiteRemainingBaseMs = timeControl.baseMs
        blackRemainingBaseMs = timeControl.baseMs
        whiteClockMs = whiteRemainingBaseMs
        blackClockMs = blackRemainingBaseMs
    }

    private fun pauseClocks() {
        if (clockRunning) {
            val elapsed = (SystemClock.elapsedRealtime() - clockTurnStartMs).coerceAtLeast(0L)
            if (clockActiveSide == 0) {
                whiteRemainingBaseMs = (whiteRemainingBaseMs - elapsed).coerceAtLeast(0L)
                whiteClockMs = whiteRemainingBaseMs
            } else {
                blackRemainingBaseMs = (blackRemainingBaseMs - elapsed).coerceAtLeast(0L)
                blackClockMs = blackRemainingBaseMs
            }
            clockRunning = false
        }
        clockJob?.cancel()
        clockJob = null
    }

    private fun stopClocks() {
        pauseClocks()
    }

    private fun startClockFor(side: Int) {
        if (!timeControl.isTimed || posState.isOver || gameOutcomePgn != null) return
        if (clockRunning && clockActiveSide == side) return
        pauseClocks()
        clockActiveSide = side
        clockTurnStartMs = SystemClock.elapsedRealtime()
        clockRunning = true
        clockJob = scope.launch {
            while (isActive && clockRunning) {
                val elapsed = (SystemClock.elapsedRealtime() - clockTurnStartMs).coerceAtLeast(0L)
                if (side == 0) {
                    val rem = (whiteRemainingBaseMs - elapsed).coerceAtLeast(0L)
                    whiteClockMs = rem
                    if (rem <= 0L) {
                        whiteRemainingBaseMs = 0L
                        clockRunning = false
                        handleFlagTimeout(
                            loserWhite = true,
                            sendRemote = (playMode == PlayMode.FRIEND && isLocalHumanTurn())
                        )
                        break
                    }
                } else {
                    val rem = (blackRemainingBaseMs - elapsed).coerceAtLeast(0L)
                    blackClockMs = rem
                    if (rem <= 0L) {
                        blackRemainingBaseMs = 0L
                        clockRunning = false
                        handleFlagTimeout(
                            loserWhite = false,
                            sendRemote = (playMode == PlayMode.FRIEND && isLocalHumanTurn())
                        )
                        break
                    }
                }
                delay(100L)
            }
        }
    }

    private fun handleFlagTimeout(loserWhite: Boolean, sendRemote: Boolean) {
        if (gameOutcomePgn != null) return
        stopAllSearch()
        clockJob?.cancel()
        clockJob = null
        clockRunning = false
        if (loserWhite) {
            whiteRemainingBaseMs = 0L
            whiteClockMs = 0L
        } else {
            blackRemainingBaseMs = 0L
            blackClockMs = 0L
        }
        if (sendRemote && connState == ConnectionState.CONNECTED) {
            currentTransport()?.send(NetMessage.Timeout(loserWhite))
        }
        val res = if (loserWhite) -1 else 1
        markGameFinished(res, "просрочено время")
        if (autoSavePlayedGames && movesInt.isNotEmpty()) {
            autoSaveFinishedGame(res, "просрочено время")
        }
        statusMessage = if (loserWhite) "Время вышло: 0-1" else "Время вышло: 1-0"
    }

    private fun engineTimeBudgetMs(remMs: Long, incMs: Long, plies: Int): Long {
        val movesToGo = if (plies < 24) 38.0 else 28.0
        val target = remMs / movesToGo + incMs * 0.75
        val reserve = minOf(remMs * 0.25, 1500.0)
        val cap = maxOf(40.0, minOf(remMs * 0.30, remMs - reserve))
        return target.toLong().coerceIn(40L, cap.toLong())
    }

    private fun maybeTriggerTurnAction() {
        if (currentSection != AppSection.PLAY || playInSetup) return
        if (posState.isOver || gameOutcomePgn != null) return
        when (playMode) {
            PlayMode.PLAY_WHITE, PlayMode.PLAY_BLACK -> {
                val aiSide = if (playMode == PlayMode.PLAY_WHITE) 1 else 0
                if (timeControl.isTimed && (movesInt.isNotEmpty() || posState.side == aiSide)) {
                    startClockFor(posState.side)
                }
                if (cursorPly == movesInt.size && posState.side == aiSide && activeEngineReady) {
                    requestAiMove()
                }
            }
            PlayMode.FRIEND -> {
                if (timeControl.isTimed && movesInt.isNotEmpty() && connState == ConnectionState.CONNECTED) {
                    startClockFor(posState.side)
                }
            }
            PlayMode.ANALYZE -> Unit
        }
    }

    private fun requestAiMove() {
        if (!activeEngineReady || engineThinking) return
        engineThinking = true
        aiThinkSims = 0
        aiThinkNps = 0
        val timed = timeControl.isTimed
        val aiRemMs = if (posState.side == 0) whiteRemainingBaseMs else blackRemainingBaseMs
        val maxTimeMs = if (timed) engineTimeBudgetMs(aiRemMs, timeControl.incMs, movesInt.size) else 0L
        val prefix = movesInt.toIntArray()
        val fen = effectiveStartFen

        if (activeEngine == ActiveEngine.STOCKFISH) {
            val isGothic = customStartFen.isBlank() && variant == Variant.GOTHIC
            val budgetMs = if (timed) maxTimeMs else fsfMoveTimeMs.toLong()
            statusMessage = "Stockfish думает…"
            scope.launch {
                try {
                    val snap = fsf.searchOnce(
                        moves = prefix,
                        startFen = fen,
                        isGothic = isGothic,
                        opts = currentFsfOptions(),
                        multipv = 1,
                        maxTimeMs = budgetMs,
                        applyStrength = true,
                        onProgress = { s ->
                            scope.launch {
                                if (engineThinking) {
                                    aiThinkSims = s.sims
                                    aiThinkNps = s.nps
                                    statusMessage = "Stockfish думает: D ${s.depth} · ${s.nodes} узл. · ${s.nps} узл/с"
                                }
                            }
                        }
                    )
                    engineThinking = false
                    aiThinkSims = 0
                    aiThinkNps = 0
                    if (gameOutcomePgn != null) return@launch
                    if (playMode != PlayMode.PLAY_WHITE && playMode != PlayMode.PLAY_BLACK) return@launch
                    evalsByPly[prefix.size] = MctsController.snapshotWhitePct(snap)
                    if (showHintsWhenPlaying) currentSnapshot = snap
                    val best = snap.moves.firstOrNull()?.move ?: legalMoves.firstOrNull()
                    if (best != null && cursorPly == prefix.size) {
                        playMove(best)
                        statusMessage = "Ход Stockfish: ${NativeEngine.moveUci(best)} (D ${snap.depth}, ${snap.nps} узл/с)"
                    }
                } catch (t: Throwable) {
                    engineThinking = false
                    aiThinkSims = 0
                    aiThinkNps = 0
                    statusMessage = "Ошибка Stockfish: ${t.message}"
                }
            }
            return
        }

        val targetSims = if (timed) 0 else playNodes
        val batchSize = when {
            timed && maxTimeMs < 1200L -> 2
            timed && maxTimeMs < 3000L -> 4
            timed -> 8
            else -> playNodes.coerceIn(1, 8)
        }
        statusMessage = when {
            timed -> "Сеть думает: 0 узл.…"
            playNodes > 1 -> "Сеть думает: 0 / $playNodes узл.…"
            else -> "Сеть думает…"
        }
        scope.launch {
            try {
                val snap = mcts.searchOnce(
                    moves = prefix,
                    startFen = fen,
                    sims = targetSims,
                    batchSize = batchSize,
                    cpuct = cpuct,
                    contempt = contempt,
                    maxTimeMs = maxTimeMs,
                    onProgress = { s ->
                        scope.launch {
                            if (engineThinking) {
                                aiThinkSims = s.sims
                                aiThinkNps = s.nps
                                statusMessage = when {
                                    timed -> "Сеть думает: ${s.sims} узл. · ${s.nps} узл/с"
                                    playNodes > 1 -> "Сеть думает: ${s.sims} / $playNodes узл. · ${s.nps} узл/с"
                                    else -> "Сеть думает…"
                                }
                            }
                        }
                    }
                )
                engineThinking = false
                aiThinkSims = 0
                aiThinkNps = 0
                if (gameOutcomePgn != null) return@launch
                if (playMode != PlayMode.PLAY_WHITE && playMode != PlayMode.PLAY_BLACK) return@launch
                evalsByPly[prefix.size] = MctsController.snapshotWhitePct(snap)
                if (showHintsWhenPlaying) currentSnapshot = snap
                val best = pickPlayMove(snap) ?: legalMoves.firstOrNull()
                if (best != null && cursorPly == prefix.size) {
                    playMove(best)
                    statusMessage = "Ход сети: ${NativeEngine.moveUci(best)} (${snap.sims} узл., ${snap.nps} узл/с)"
                }
            } catch (t: Throwable) {
                engineThinking = false
                aiThinkSims = 0
                aiThinkNps = 0
                statusMessage = "Ошибка хода сети: ${t.message}"
            }
        }
    }

    private fun pickPlayMove(snap: SearchSnapshot): Int? {
        val list = snap.moves
        if (list.isEmpty()) return null
        val temp = playTemp
        if (temp <= 0.05f || list.size <= 1) return list.first().move
        val invT = 1.0 / temp.toDouble()
        val weights = DoubleArray(list.size)
        var sum = 0.0
        for (i in list.indices) {
            val m = list[i]
            val base = if (playNodes <= 5) maxOf(m.prior.toDouble(), 1e-4) else maxOf(m.visits.toDouble(), 0.5)
            val w = base.pow(invT)
            weights[i] = w
            sum += w
        }
        if (sum <= 0.0) return list.first().move
        var r = Random.nextDouble() * sum
        for (i in list.indices) {
            r -= weights[i]
            if (r <= 0.0) return list[i].move
        }
        return list.last().move
    }

    fun openPositionInAnalysis(ply: Int) {
        stopAllSearch()
        playMode = PlayMode.ANALYZE
        seekPly(ply)
        currentSection = AppSection.ANALYSIS
        if (activeEngineReady) startAnalysis()
    }

    fun openGameReviewAndAnalyze() {
        showGameOverDialog = false
        stopAllSearch()
        playMode = PlayMode.ANALYZE
        currentSection = AppSection.GAME_REVIEW
        if (activeEngineReady && movesInt.isNotEmpty() && reviewsByPly.isEmpty()) {
            startFullGameReview()
        }
    }

    fun startFullGameReview() {
        if (!activeEngineReady || movesInt.isEmpty() || reviewRunning) return
        stopAllSearch()
        playMode = PlayMode.ANALYZE
        reviewRunning = true
        reviewsByPly.clear()
        reviewProgressText = "Подготовка разбора…"
        val gameMoves = movesInt.toIntArray()
        val fen = effectiveStartFen
        val useFsf = activeEngine == ActiveEngine.STOCKFISH
        val isGothic = customStartFen.isBlank() && variant == Variant.GOTHIC
        reviewJob = scope.launch {
            try {
                val res = if (useFsf) {
                    fsf.reviewFullGame(
                        moves = gameMoves,
                        startFen = fen,
                        isGothic = isGothic,
                        opts = currentFsfOptions(),
                        timeMsPerPly = fsfReviewTimeMs.toLong()
                    ) { done, total, ply, whitePct ->
                        scope.launch {
                            evalsByPly[ply] = whitePct
                            reviewProgressText = "Разбор FSF: $done / $total поз."
                        }
                    }
                } else {
                    mcts.reviewFullGame(
                        moves = gameMoves,
                        startFen = fen,
                        simsPerPly = reviewNodesPerPly
                    ) { done, total, ply, whitePct, _ ->
                        scope.launch {
                            evalsByPly[ply] = whitePct
                            reviewProgressText = "Разбор: $done / $total поз."
                        }
                    }
                }
                reviewsByPly.putAll(res)
                val mistakes = res.values.count { it.nag.isNotEmpty() }
                val avgDrop = if (res.isNotEmpty()) res.values.map { it.winDropPct }.average() else 0.0
                reviewProgressText = "Готово · неточностей: $mistakes · ср. потеря: ${String.format("%.1f%%", avgDrop)}"
                statusMessage = reviewProgressText
            } catch (_: Throwable) {
                reviewProgressText = "Разбор остановлен"
            } finally {
                reviewRunning = false
            }
        }
    }

    fun saveCurrentGameManually(resultOverride: Int? = null) {
        if (movesInt.isEmpty()) {
            statusMessage = "Нет ходов для сохранения"
            return
        }
        val res = resultOverride ?: if (posState.isOver) posState.result.toInt() else {
            val lastEval = evalsByPly[movesInt.size] ?: 50f
            when {
                lastEval >= 62f -> 1
                lastEval <= 38f -> -1
                else -> 0
            }
        }
        autoSaveFinishedGame(res, if (posState.isOver) drawOrMateReason() else "сохранено вручную", force = true)
    }

    private fun autoSaveFinishedGame(result: Int, termText: String, force: Boolean = false) {
        if (movesInt.isEmpty()) return
        val id = currentGameSavedId ?: UUID.randomUUID().toString()
        currentGameSavedId = id
        val aiName = if (activeEngine == ActiveEngine.STOCKFISH) {
            if (fsfNnueInstalled) "Fairy-Stockfish NNUE" else "Fairy-Stockfish"
        } else {
            "CapablancaNet"
        }
        val (wName, bName, src) = when (playMode) {
            PlayMode.PLAY_WHITE -> Triple("Игрок", aiName, "vs_ai")
            PlayMode.PLAY_BLACK -> Triple(aiName, "Игрок", "vs_ai")
            PlayMode.FRIEND -> {
                val me = Build.MODEL.take(18)
                val tp = if (activeNetTransport == TransportKind.BLUETOOTH) "vs_friend_bt" else "vs_friend_wifi"
                if (localPlaysWhiteInMp) Triple(me, remotePeerName, tp) else Triple(remotePeerName, me, tp)
            }
            PlayMode.ANALYZE -> Triple("Анализ Б", "Анализ Ч", "analysis")
        }
        val game = SavedGame(
            id = id,
            createdAtMs = System.currentTimeMillis(),
            variantId = variant.id,
            startFen = customStartFen,
            whiteName = wName,
            blackName = bName,
            result = result,
            termText = termText,
            sourceTag = src,
            movesInt = movesInt,
            movesUci = movesUci,
            exported = false
        )
        scope.launch {
            savedGames = withContext(Dispatchers.IO) { archiveRepo.saveGame(game) }
            refreshBookOnly()
            if (force) statusMessage = "Партия сохранена в архив (${game.resultPgn})"
        }
    }

    fun deleteSavedGame(id: String) {
        scope.launch {
            savedGames = withContext(Dispatchers.IO) { archiveRepo.deleteGame(id) }
            refreshBookOnly()
        }
    }

    fun shareExportedPgn(onlyUnexported: Boolean) {
        val list = if (onlyUnexported) savedGames.filter { !it.exported } else savedGames
        if (list.isEmpty()) {
            statusMessage = "Нет партий для выгрузки"
            return
        }
        scope.launch {
            val (file, uri) = withContext(Dispatchers.IO) { archiveRepo.writeExportFile(list) }
            savedGames = withContext(Dispatchers.IO) { archiveRepo.markExported(list.map { it.id }.toSet()) }
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "application/x-chess-pgn"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Capablanca Archive Export (${list.size} games)")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(intent, "Выгрузить ${list.size} парт. (${file.name})")
            chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(chooser)
            statusMessage = "Выгружено ${list.size} парт. в ${file.name}"
        }
    }

    fun writePgnToUri(uri: Uri, onlyUnexported: Boolean) {
        val list = if (onlyUnexported) savedGames.filter { !it.exported } else savedGames
        if (list.isEmpty()) {
            statusMessage = "Нет партий для сохранения"
            return
        }
        scope.launch {
            val text = withContext(Dispatchers.IO) { archiveRepo.buildPgnText(list) }
            withContext(Dispatchers.IO) {
                context.contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(text.toByteArray(Charsets.UTF_8))
                }
            }
            savedGames = withContext(Dispatchers.IO) { archiveRepo.markExported(list.map { it.id }.toSet()) }
            statusMessage = "Сохранено ${list.size} парт. в PGN (готово для import_pgn.py)"
        }
    }

    private fun currentTransport() = when (activeNetTransport ?: activeTransport) {
        TransportKind.WIFI -> wifiTransport
        TransportKind.BLUETOOTH -> btTransport
    }

    fun hostGame(kind: TransportKind, hostAsWhite: Boolean, tc: TimeControlPreset = timeControl) {
        disconnectFriend()
        timeControl = tc
        activeTransport = kind
        activeNetTransport = kind
        friendIsHost = true
        localPlaysWhiteInMp = hostAsWhite
        if (kind == TransportKind.WIFI) wifiTransport.startHost() else btTransport.startHost()
    }

    fun discoverPeers(kind: TransportKind) {
        activeTransport = kind
        if (kind == TransportKind.WIFI) wifiTransport.startDiscovery() else btTransport.startDiscovery()
    }

    fun joinPeer(kind: TransportKind, endpointId: String) {
        disconnectFriend()
        activeTransport = kind
        activeNetTransport = kind
        friendIsHost = false
        if (kind == TransportKind.WIFI) wifiTransport.connectTo(endpointId) else btTransport.connectTo(endpointId)
    }

    fun disconnectFriend() {
        wifiTransport.disconnect()
        btTransport.disconnect()
        connState = ConnectionState.IDLE
        connStatus = "Отключено"
        pendingDrawOffer = false
    }

    fun offerDrawFriend() {
        if (connState == ConnectionState.CONNECTED) {
            currentTransport()?.send(NetMessage.DrawOffer)
            statusMessage = "Предложение ничьей отправлено"
        }
    }

    fun acceptDrawFriend() {
        if (connState == ConnectionState.CONNECTED) {
            currentTransport()?.send(NetMessage.DrawAccept)
            pendingDrawOffer = false
            stopClocks()
            markGameFinished(0, "согласие на ничью")
            autoSaveFinishedGame(0, "согласие на ничью", force = true)
            statusMessage = "Ничья по соглашению"
        }
    }

    fun startNewFriendMatch() {
        if (connState != ConnectionState.CONNECTED) return
        localPlaysWhiteInMp = !localPlaysWhiteInMp
        playMode = PlayMode.FRIEND
        flipped = !localPlaysWhiteInMp
        customStartFen = ""
        newGame(keepMode = true)
        currentTransport()?.send(
            NetMessage.NewGame(
                variant.id,
                hostPlaysWhite = localPlaysWhiteInMp,
                tcBaseSec = timeControl.baseSec,
                tcIncSec = timeControl.incSec
            )
        )
    }

    private fun onTransportState(kind: TransportKind, state: ConnectionState, message: String) {
        scope.launch {
            activeNetTransport = kind
            connState = state
            connStatus = message
            if (state == ConnectionState.CONNECTED) {
                playMode = PlayMode.FRIEND
                playInSetup = false
                customStartFen = ""
                if (friendIsHost) {
                    flipped = !localPlaysWhiteInMp
                    newGame(keepMode = true)
                    currentTransport()?.send(
                        NetMessage.Hello(
                            Build.MODEL.take(18),
                            variant.id,
                            localPlaysWhiteInMp,
                            timeControl.baseSec,
                            timeControl.incSec
                        )
                    )
                } else {
                    currentTransport()?.send(
                        NetMessage.Hello(Build.MODEL.take(18), variant.id, true)
                    )
                }
                currentSection = AppSection.PLAY
            }
        }
    }

    private fun handleRemoteMessage(msg: NetMessage) {
        when (msg) {
            is NetMessage.Hello -> {
                remotePeerName = msg.peerName.ifBlank { "Друг" }
                if (!friendIsHost) {
                    variant = if (msg.variantId == Variant.GOTHIC.id) Variant.GOTHIC else Variant.CAPABLANCA
                    timeControl = TimeControlPreset.fromSeconds(msg.tcBaseSec, msg.tcIncSec)
                    customStartFen = ""
                    localPlaysWhiteInMp = !msg.hostPlaysWhite
                    flipped = !localPlaysWhiteInMp
                    playMode = PlayMode.FRIEND
                    newGame(keepMode = true)
                }
                currentSection = AppSection.PLAY
                statusMessage = "Игра с $remotePeerName (${if (localPlaysWhiteInMp) "белые" else "чёрные"})"
            }
            is NetMessage.Move -> {
                val mv = NativeEngine.parseUci(movesInt.toIntArray(), effectiveStartFen, msg.uci)
                if (mv != 0) playMove(mv, fromRemote = true, remoteWhiteMs = msg.whiteMs, remoteBlackMs = msg.blackMs)
            }
            NetMessage.Resign -> {
                stopClocks()
                val res = if (localPlaysWhiteInMp) 1 else -1
                markGameFinished(res, "сдача соперника")
                autoSaveFinishedGame(res, "сдача соперника", force = true)
                statusMessage = "$remotePeerName сдался!"
            }
            NetMessage.DrawOffer -> {
                pendingDrawOffer = true
                statusMessage = "$remotePeerName предлагает ничью"
            }
            NetMessage.DrawAccept -> {
                stopClocks()
                pendingDrawOffer = false
                markGameFinished(0, "согласие на ничью")
                autoSaveFinishedGame(0, "согласие на ничью", force = true)
                statusMessage = "Соперник принял ничью"
            }
            is NetMessage.NewGame -> {
                variant = if (msg.variantId == Variant.GOTHIC.id) Variant.GOTHIC else Variant.CAPABLANCA
                timeControl = TimeControlPreset.fromSeconds(msg.tcBaseSec, msg.tcIncSec)
                customStartFen = ""
                localPlaysWhiteInMp = !msg.hostPlaysWhite
                flipped = !localPlaysWhiteInMp
                playMode = PlayMode.FRIEND
                newGame(keepMode = true)
                statusMessage = "Новая партия с $remotePeerName"
            }
            is NetMessage.Timeout -> {
                handleFlagTimeout(loserWhite = msg.loserWhite, sendRemote = false)
            }
        }
    }

    private fun refreshPosition() {
        val prefix = movesInt.take(cursorPly).toIntArray()
        val fen = effectiveStartFen
        pieces = NativeEngine.pieces(prefix, fen)
        legalMoves = NativeEngine.legalMoves(prefix, fen)
        posState = NativeEngine.positionState(prefix, fen)
        bookMoves = bookManager.lookup(prefix, variant, customStartFen, savedGames)
    }

    private fun refreshBookOnly() {
        val prefix = movesInt.take(cursorPly).toIntArray()
        bookMoves = bookManager.lookup(prefix, variant, customStartFen, savedGames)
    }

    fun scoreLabelForCurrent(): String {
        if (posState.isOver) {
            return when {
                posState.result > 0.5f -> "1-0"
                posState.result < -0.5f -> "0-1"
                else -> "½-½"
            }
        }
        val top = currentSnapshot.moves.firstOrNull()
        if (top != null) {
            val mateTag = com.capablanca.chess.ui.formatMateLabelOrNull(top)
            if (mateTag != null) {
                val whiteToMove = currentSnapshot.stm == 0
                val whiteWins = if (mateTag.startsWith("-")) !whiteToMove else whiteToMove
                val nMoves = mateTag.removePrefix("-").removePrefix("#")
                return if (whiteWins) "Мат #$nMoves" else "-Мат #$nMoves"
            }
        }
        val pct = currentEvalWhitePct()
        if (currentSnapshot.isUci) {
            if (currentSnapshot.rootMateIn != 0) {
                val m = currentSnapshot.rootMateIn
                return if (m > 0) "Мат #$m" else "-Мат #${-m}"
            }
            if (currentSnapshot.hasCp) {
                return "${String.format("%+.2f", currentSnapshot.rootCp / 100f)} (${pct.toInt()}%)"
            }
        }
        return if (currentSnapshot.sims > 0) {
            val qWhite = if (currentSnapshot.stm == 0) currentSnapshot.rootQ else -currentSnapshot.rootQ
            "${pct.toInt()}% (${String.format("%+.2f", qWhite)})"
        } else {
            "${pct.toInt()}%"
        }
    }

    fun currentEvalWhitePct(): Float {
        if (posState.isOver) {
            return when {
                posState.result > 0.5f -> 100f
                posState.result < -0.5f -> 0f
                else -> 50f
            }
        }
        return evalsByPly[cursorPly] ?: 50f
    }

    private fun drawOrMateReason(): String {
        if (!posState.isOver) return ""
        if (posState.result != 0f) return "мат"
        return when (posState.drawReason) {
            0 -> "пат"
            1 -> "50 ходов"
            2 -> "троекратное повторение"
            3 -> "недостаток материала"
            else -> "ничья"
        }
    }

    fun release() {
        stopAllSearch()
        stopClocks()
        disconnectFriend()
        fsf.shutdown()
        mcts.release()
        bookManager.close()
        evaluator.close()
        scope.cancel()
    }

    companion object {
        fun snapPlayNodes(v: Float): Int {
            val n = v.roundToInt().coerceIn(1, 1600)
            return when {
                n < 10 -> n
                n < 50 -> (n / 5f).roundToInt() * 5
                else -> ((n / 50f).roundToInt() * 50).coerceAtLeast(50)
            }
        }
    }
}
