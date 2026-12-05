package com.capablanca.chess.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.EnumSet

enum class ComputeBackend(val id: String, val label: String) {
    AUTO("auto", "Авто (NPU / GPU / CPU)"),
    NEUROPILOT("neuropilot", "MediaTek NeuroPilot (NPU)"),
    QNN_HTP("qnn", "Qualcomm QNN (HTP NPU)"),
    NNAPI_FP16("nnapi_fp16", "Android NNAPI (FP16)"),
    CPU("cpu", "CPU (XNNPACK)")
}

class OnnxEvaluator(private val context: Context) {
    companion object {
        const val MODEL_ASSET = "capablanca_latest.onnx"
        const val INPUT_PLANES = 139
        const val BOARD_H = 8
        const val BOARD_W = 10
        const val PLANE_ELEMS = INPUT_PLANES * BOARD_H * BOARD_W
        const val POLICY_SIZE = 7000
        const val MAX_BATCH = 16

        @Volatile
        private var neuroPilotRegistered = false
        private val registerLock = Any()
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "board"
    private var outputNames: List<String> = listOf("policy", "q", "d", "m")

    var activeBackendDesc: String = "не загружена"
        private set
    var activeBackend: ComputeBackend = ComputeBackend.CPU
        private set

    val directBuffer: ByteBuffer = ByteBuffer
        .allocateDirect(MAX_BATCH * PLANE_ELEMS * 4)
        .order(ByteOrder.nativeOrder())
    private val directFloats: FloatBuffer = directBuffer.asFloatBuffer()

    val outPol = FloatArray(MAX_BATCH * POLICY_SIZE)
    val outQ = FloatArray(MAX_BATCH)
    val outD = FloatArray(MAX_BATCH)
    val outM = FloatArray(MAX_BATCH)

    @Synchronized
    fun ensureLoaded(
        backend: ComputeBackend,
        cpuThreads: Int = 4,
        onStatus: (String) -> Unit = {}
    ): Result<String> {
        return try {
            val modelFile = ensureModelExtracted(onStatus)
            closeSession()
            val (sess, desc, actual) = createSessionWithFallback(modelFile, backend, cpuThreads)
            session = sess
            activeBackendDesc = desc
            activeBackend = actual
            inputName = sess.inputNames.firstOrNull() ?: "board"
            outputNames = sess.outputNames.toList()
            Result.success(desc)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    private fun ensureModelExtracted(onStatus: (String) -> Unit): File {
        val dir = context.noBackupFilesDir ?: context.filesDir
        val dst = File(dir, MODEL_ASSET)
        val expectedSize = context.assets.openFd(MODEL_ASSET).use { it.length }
        if (dst.exists() && dst.length() == expectedSize) return dst

        val sizeMb = expectedSize / (1024f * 1024f)
        onStatus(String.format("Копирование встроенной сети (%.0f МБ)…", sizeMb))
        val tmp = File(dir, "$MODEL_ASSET.tmp")
        context.assets.open(MODEL_ASSET).use { input ->
            FileOutputStream(tmp).use { out ->
                val buf = ByteArray(1024 * 1024)
                while (true) {
                    val r = input.read(buf)
                    if (r <= 0) break
                    out.write(buf, 0, r)
                }
                out.fd.sync()
            }
        }
        if (dst.exists()) dst.delete()
        tmp.renameTo(dst)
        clearEpCache()
        return dst
    }

    private fun socOrderForAuto(): List<ComputeBackend> {
        val hint = buildString {
            if (Build.VERSION.SDK_INT >= 31) {
                append(Build.SOC_MANUFACTURER).append(' ')
                append(Build.SOC_MODEL).append(' ')
            }
            append(Build.HARDWARE).append(' ').append(Build.BOARD)
        }.lowercase()

        return when {
            hint.contains("mediatek") || hint.contains("mt6") || hint.contains("mt8") || hint.contains("dimensity") ->
                listOf(ComputeBackend.NEUROPILOT, ComputeBackend.NNAPI_FP16, ComputeBackend.CPU)
            hint.contains("qualcomm") || hint.contains("qcom") || hint.contains("snapdragon") || hint.contains("sm8") || hint.contains("sm7") ->
                listOf(ComputeBackend.QNN_HTP, ComputeBackend.NNAPI_FP16, ComputeBackend.CPU)
            else ->
                listOf(ComputeBackend.NEUROPILOT, ComputeBackend.QNN_HTP, ComputeBackend.NNAPI_FP16, ComputeBackend.CPU)
        }
    }

    private fun createSessionWithFallback(
        modelFile: File,
        requested: ComputeBackend,
        cpuThreads: Int
    ): Triple<OrtSession, String, ComputeBackend> {
        val threads = cpuThreads.coerceIn(1, 8)
        val candidates = if (requested == ComputeBackend.AUTO) {
            socOrderForAuto()
        } else {
            listOf(requested, ComputeBackend.NNAPI_FP16, ComputeBackend.CPU).distinct()
        }

        var firstFailReason: String? = null
        for (cand in candidates) {
            val res = tryCreateForBackend(modelFile, cand, threads)
            if (res.isSuccess) {
                val (sess, desc) = res.getOrThrow()
                Log.i("CapablancaORT", "Backend ready: $cand -> $desc")
                val suffix = if (requested != ComputeBackend.AUTO && cand != requested && firstFailReason != null) {
                    " (откат с ${requested.label}: $firstFailReason)"
                } else ""
                return Triple(sess, "$desc$suffix", cand)
            } else {
                val err = res.exceptionOrNull()
                Log.w("CapablancaORT", "Backend $cand failed: ${err?.message}", err)
                if (firstFailReason == null && cand == requested) {
                    firstFailReason = err?.message?.take(38) ?: "не поддерживается"
                }
            }
        }

        val opts = cpuSessionOptions(threads)
        val s = env.createSession(modelFile.absolutePath, opts)
        return Triple(s, "CPU (${threads}T · XNNPACK)", ComputeBackend.CPU)
    }

    private fun epCacheDir(): File =
        File(context.noBackupFilesDir ?: context.filesDir, "ep_cache").apply { mkdirs() }

    fun clearEpCache() {
        epCacheDir().listFiles()?.forEach { it.deleteRecursively() }
    }

    fun epCacheStatus(): String {
        val files = epCacheDir().listFiles()?.filter { it.isFile && it.length() > 0L }.orEmpty()
        if (files.isEmpty()) return "кеш графа ещё не создан"
        val mb = files.sumOf { it.length() } / (1024f * 1024f)
        return String.format("кеш есть (%.1f МБ)", mb)
    }

    private fun createWithEpContext(
        modelFile: File,
        backend: ComputeBackend,
        buildOpts: (OrtSession.SessionOptions) -> Unit
    ): OrtSession {
        val ctxFile = File(epCacheDir(), "ctx_${backend.id}_${modelFile.length()}.onnx")
        if (ctxFile.exists() && ctxFile.length() > 0L) {
            try {
                val opts = OrtSession.SessionOptions().apply(buildOpts)
                return env.createSession(ctxFile.absolutePath, opts)
            } catch (t: Throwable) {
                Log.w("CapablancaORT", "Cached EP context load failed for $backend, recompiling", t)
                ctxFile.delete()
            }
        }
        try {
            val opts = OrtSession.SessionOptions().apply {
                buildOpts(this)
                addConfigEntry("ep.context_enable", "1")
                addConfigEntry("ep.context_file_path", ctxFile.absolutePath)
                addConfigEntry("ep.context_embed_mode", "1")
            }
            return env.createSession(modelFile.absolutePath, opts)
        } catch (t: Throwable) {
            Log.w("CapablancaORT", "EP context dump not supported for $backend (${t.message}), using direct load")
            if (ctxFile.exists()) ctxFile.delete()
            val opts = OrtSession.SessionOptions().apply(buildOpts)
            return env.createSession(modelFile.absolutePath, opts)
        }
    }

    private fun tryCreateForBackend(
        modelFile: File,
        backend: ComputeBackend,
        threads: Int
    ): Result<Pair<OrtSession, String>> {
        return when (backend) {
            ComputeBackend.NEUROPILOT -> runCatching {
                ensureNeuroPilotRegistered()
                val allDevices = env.getEpDevices()
                Log.i("CapablancaORT", "All EP devices (${allDevices.size}): " +
                    allDevices.joinToString { "${it.epName}[${it.epVendor}/${it.device.type}]" })
                val devices = allDevices.filter {
                    it.epName.contains("NeuroPilot", ignoreCase = true) ||
                        it.epName.contains("Neuron", ignoreCase = true)
                }
                check(devices.isNotEmpty()) { "NeuroPilot EP не найден на устройстве" }
                val tLoad = System.nanoTime()
                val s = createWithEpContext(modelFile, backend) { opts ->
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    opts.setSymbolicDimensionValue("batch", 8L)
                    opts.setIntraOpNumThreads(threads)
                    opts.addExecutionProvider(
                        devices,
                        mapOf(
                            "NEURON_FLAG_USE_FP16" to "1",
                            "NEURON_FLAG_MIN_GROUP_SIZE" to "1"
                        )
                    )
                }
                val loadMs = (System.nanoTime() - tLoad) / 1_000_000.0
                Log.i("CapablancaORT", "NeuroPilot session created in ${"%.0f".format(loadMs)} ms")
                s to "MediaTek NeuroPilot NPU + CPU(${threads}T)"
            }

            ComputeBackend.QNN_HTP -> runCatching {
                val htpLib = File(context.applicationInfo.nativeLibraryDir, "libQnnHtp.so")
                val qnnOpts = LinkedHashMap<String, String>().apply {
                    put("backend_type", "htp")
                    if (htpLib.exists()) put("backend_path", htpLib.absolutePath)
                    put("htp_performance_mode", "burst")
                    put("htp_graph_finalization_optimization_mode", "3")
                    put("enable_htp_fp16_precision", "1")
                }
                val s = createWithEpContext(modelFile, backend) { opts ->
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    opts.setIntraOpNumThreads(threads)
                    val addQnnMethod = opts::class.java.getMethod("addQnn", Map::class.java)
                    addQnnMethod.invoke(opts, qnnOpts)
                }
                s to "Qualcomm QNN HTP NPU + CPU(${threads}T)"
            }

            ComputeBackend.NNAPI_FP16 -> runCatching {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setSymbolicDimensionValue("batch", 8L)
                    setIntraOpNumThreads(threads)
                    addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                }
                val s = env.createSession(modelFile.absolutePath, opts)
                s to "Android NNAPI FP16 + CPU(${threads}T)"
            }

            ComputeBackend.CPU, ComputeBackend.AUTO -> runCatching {
                val opts = cpuSessionOptions(threads)
                val s = env.createSession(modelFile.absolutePath, opts)
                s to "CPU (${threads}T · XNNPACK)"
            }
        }
    }

    private fun ensureNeuroPilotRegistered() {
        if (neuroPilotRegistered) return
        synchronized(registerLock) {
            if (neuroPilotRegistered) return
            runCatching { System.loadLibrary("neuron_op_capability") }
            val epFile = File(context.applicationInfo.nativeLibraryDir, "libonnxruntime_providers_neuropilot.so")
            check(epFile.exists()) { "Нет libonnxruntime_providers_neuropilot.so" }
            env.registerExecutionProviderLibrary("NeuroPilotExecutionProvider", epFile.absolutePath)
            neuroPilotRegistered = true
        }
    }

    private fun cpuSessionOptions(threads: Int): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
            try {
                addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
            } catch (_: Throwable) {
            }
        }
    }

    fun inferBatch(count: Int): Boolean {
        val s = session ?: return false
        if (count <= 0 || count > MAX_BATCH) return false
        return try {
            val runBatch = if ((activeBackend == ComputeBackend.NEUROPILOT || activeBackend == ComputeBackend.NNAPI_FP16) && count <= 8) 8 else count
            directFloats.clear()
            directFloats.limit(runBatch * PLANE_ELEMS)
            val shape = longArrayOf(runBatch.toLong(), INPUT_PLANES.toLong(), BOARD_H.toLong(), BOARD_W.toLong())
            OnnxTensor.createTensor(env, directFloats, shape).use { tensor ->
                s.run(mapOf(inputName to tensor)).use { outputs ->
                    val polVal = outputs.get(outputNames.getOrElse(0) { "policy" }).get() as OnnxTensor
                    val qVal = outputs.get(outputNames.getOrElse(1) { "q" }).get() as OnnxTensor
                    val dVal = outputs.get(outputNames.getOrElse(2) { "d" }).get() as OnnxTensor
                    val mVal = outputs.get(outputNames.getOrElse(3) { "m" }).get() as OnnxTensor

                    polVal.floatBuffer.get(outPol, 0, count * POLICY_SIZE)
                    qVal.floatBuffer.get(outQ, 0, count)
                    dVal.floatBuffer.get(outD, 0, count)
                    mVal.floatBuffer.get(outM, 0, count)
                    sanitize(count)
                    true
                }
            }
        } catch (t: Throwable) {
            Log.e("CapablancaORT", "inferBatch failed (count=$count, backend=$activeBackend)", t)
            false
        }
    }

    private fun sanitize(count: Int) {
        val pLen = count * POLICY_SIZE
        for (i in 0 until pLen) {
            if (!outPol[i].isFinite() || outPol[i] < 0f) outPol[i] = 0f
        }
        for (i in 0 until count) {
            if (!outQ[i].isFinite()) outQ[i] = 0f
            outQ[i] = outQ[i].coerceIn(-1f, 1f)
            if (!outD[i].isFinite()) outD[i] = 0f
            outD[i] = outD[i].coerceIn(0f, 1f)
            if (!outM[i].isFinite()) outM[i] = 0f
        }
    }

    private fun closeSession() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
    }

    @Synchronized
    fun close() {
        closeSession()
    }
}
