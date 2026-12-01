#include <jni.h>

#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "engine.h"
#include "search_mobile.h"

namespace {

std::string jstring_to_std(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

std::vector<uint32_t> jintarray_to_u32(JNIEnv* env, jintArray arr) {
    if (!arr) return {};
    jsize n = env->GetArrayLength(arr);
    std::vector<jint> tmp(static_cast<size_t>(n));
    env->GetIntArrayRegion(arr, 0, n, tmp.data());
    std::vector<uint32_t> out(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(tmp[i]);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeValidateFen(
    JNIEnv* env, jobject, jstring fen) {
    std::string f = jstring_to_std(env, fen);
    Engine e = Engine::from_fen(f);
    return e.valid() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jintArray JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeLegalMoves(
    JNIEnv* env, jobject, jintArray moves, jstring startFen) {
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    if (!e.valid()) return env->NewIntArray(0);
    auto legal = e.legal_moves();
    jintArray res = env->NewIntArray(static_cast<jsize>(legal.size()));
    if (!legal.empty()) {
        env->SetIntArrayRegion(res, 0, static_cast<jsize>(legal.size()),
                               reinterpret_cast<const jint*>(legal.data()));
    }
    return res;
}

JNIEXPORT jintArray JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativePieces(
    JNIEnv* env, jobject, jintArray moves, jstring startFen) {
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    if (!e.valid()) return env->NewIntArray(0);
    auto pcs = e.pieces();
    jintArray res = env->NewIntArray(static_cast<jsize>(pcs.size()));
    if (!pcs.empty()) {
        env->SetIntArrayRegion(res, 0, static_cast<jsize>(pcs.size()), pcs.data());
    }
    return res;
}

JNIEXPORT jintArray JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativePositionState(
    JNIEnv* env, jobject, jintArray moves, jstring startFen) {
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    jint state[8] = {0, 0, 0, 1, -1, 0, 0, 0};
    if (e.valid()) {
        state[0] = 1;
        state[1] = e.side();
        state[2] = e.is_check() ? 1 : 0;
        state[3] = e.is_over() ? 1 : 0;
        state[4] = e.draw_reason();
        state[5] = e.ply();
        state[6] = static_cast<jint>(std::lround(e.result()));
        state[7] = static_cast<jint>(std::lround(e.material() * 2.0f));
    }
    jintArray res = env->NewIntArray(8);
    env->SetIntArrayRegion(res, 0, 8, state);
    return res;
}

JNIEXPORT jlong JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativePositionHash(
    JNIEnv* env, jobject, jintArray moves, jstring startFen) {
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    if (!e.valid()) return 0;
    return static_cast<jlong>(e.hash());
}

JNIEXPORT jstring JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeMoveUci(
    JNIEnv* env, jobject, jint moveInt) {
    return env->NewStringUTF(move_uci(static_cast<uint32_t>(moveInt)).c_str());
}

JNIEXPORT jint JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeParseUci(
    JNIEnv* env, jobject, jintArray moves, jstring startFen, jstring uci) {
    std::string target = jstring_to_std(env, uci);
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    if (!e.valid()) return 0;
    for (uint32_t m : e.legal_moves()) {
        if (move_uci(m) == target) return static_cast<jint>(m);
    }
    return 0;
}

JNIEXPORT jstring JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeMoveCheckMark(
    JNIEnv* env, jobject, jintArray moves, jstring startFen, jint moveInt) {
    Engine e = Engine::from_moves(jintarray_to_u32(env, moves), jstring_to_std(env, startFen));
    if (!e.valid() || !e.move(static_cast<uint32_t>(moveInt))) return env->NewStringUTF("");
    if (e.is_over() && std::abs(e.result()) > 0.5f) return env->NewStringUTF("#");
    if (e.is_check()) return env->NewStringUTF("+");
    return env->NewStringUTF("");
}

JNIEXPORT jlong JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeOpenBookFd(
    JNIEnv*, jobject, jint fd, jlong offset, jlong length) {
    int dup_fd = ::dup(fd);
    auto* reader = new BookReader();
    if (!reader->open_fd(dup_fd, offset, length)) {
        delete reader;
        return 0;
    }
    return reinterpret_cast<jlong>(reader);
}

JNIEXPORT jintArray JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeLookupBook(
    JNIEnv* env, jobject, jlong handle, jlong hash) {
    if (!handle) return env->NewIntArray(0);
    auto* reader = reinterpret_cast<BookReader*>(handle);
    auto stats = reader->lookup(static_cast<uint64_t>(hash));
    std::vector<jint> flat;
    flat.reserve(stats.size() * 4);
    for (const auto& s : stats) {
        flat.push_back(static_cast<jint>(s.move));
        flat.push_back(static_cast<jint>(s.w));
        flat.push_back(static_cast<jint>(s.d));
        flat.push_back(static_cast<jint>(s.l));
    }
    jintArray res = env->NewIntArray(static_cast<jsize>(flat.size()));
    if (!flat.empty()) {
        env->SetIntArrayRegion(res, 0, static_cast<jsize>(flat.size()), flat.data());
    }
    return res;
}

JNIEXPORT jobjectArray JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeFindBookTraps(
    JNIEnv* env, jobject, jlong handle, jstring startFen,
    jint minGames, jint minWinPct, jint maxDepth, jint maxResults) {
    jclass str_cls = env->FindClass("java/lang/String");
    if (!handle || !str_cls) return env->NewObjectArray(0, str_cls, nullptr);
    auto* reader = reinterpret_cast<BookReader*>(handle);
    auto traps = reader->find_traps(
        jstring_to_std(env, startFen),
        static_cast<uint32_t>(std::max(1, minGames)),
        static_cast<double>(minWinPct),
        maxDepth,
        maxResults);

    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(traps.size()), str_cls, nullptr);
    for (size_t i = 0; i < traps.size(); ++i) {
        const auto& t = traps[i];
        std::string prefix_str;
        for (size_t k = 0; k < t.prefix.size(); ++k) {
            if (k) prefix_str += ' ';
            prefix_str += move_uci(t.prefix[k]);
        }
        std::string line = prefix_str + "|" + move_uci(t.trap_move) + "|" +
                           std::to_string(t.w) + "|" + std::to_string(t.d) + "|" +
                           std::to_string(t.l) + "|" + (t.has_bait ? "1" : "0");
        jstring js = env->NewStringUTF(line.c_str());
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), js);
        env->DeleteLocalRef(js);
    }
    return arr;
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeCloseBook(
    JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<BookReader*>(handle);
}

JNIEXPORT jlong JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeCreateTree(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new MctsTree());
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeClearTree(JNIEnv*, jobject, jlong handle) {
    if (handle) reinterpret_cast<MctsTree*>(handle)->clear();
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeFreeTree(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<MctsTree*>(handle);
}

JNIEXPORT jlong JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeCreateStopFlag(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new std::atomic<bool>(false));
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeTriggerStopFlag(JNIEnv*, jobject, jlong handle) {
    if (handle) reinterpret_cast<std::atomic<bool>*>(handle)->store(true);
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeResetStopFlag(JNIEnv*, jobject, jlong handle) {
    if (handle) reinterpret_cast<std::atomic<bool>*>(handle)->store(false);
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeFreeStopFlag(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<std::atomic<bool>*>(handle);
}

JNIEXPORT void JNICALL
Java_com_capablanca_chess_engine_NativeEngine_nativeRunSearch(
    JNIEnv* env,
    jobject,
    jlong treeHandle,
    jlong stopHandle,
    jintArray moves,
    jstring startFen,
    jint maxSims,
    jint batchSize,
    jfloat cpuct,
    jfloat contempt,
    jobject inferBuffer,
    jfloatArray outPol,
    jfloatArray outQ,
    jfloatArray outD,
    jfloatArray outM,
    jobject callback) {
    if (!treeHandle || !stopHandle || !inferBuffer || !callback) return;
    auto* tree = reinterpret_cast<MctsTree*>(treeHandle);
    auto* stop_flag = reinterpret_cast<std::atomic<bool>*>(stopHandle);
    void* buf_ptr = env->GetDirectBufferAddress(inferBuffer);
    jlong buf_cap = env->GetDirectBufferCapacity(inferBuffer);
    if (!buf_ptr || buf_cap < 139 * 80 * 4) return;

    jclass cb_cls = env->GetObjectClass(callback);
    jmethodID infer_mid = env->GetMethodID(cb_cls, "inferBatch", "(I)Z");
    jmethodID snap_mid = env->GetMethodID(
        cb_cls,
        "onSnapshot",
        "(ZFIIDDIIZ[I[I[F[F[F[F[F[F[Z[Ljava/lang/String;[Ljava/lang/String;)V");
    jclass str_cls = env->FindClass("java/lang/String");
    if (!infer_mid || !snap_mid || !str_cls) return;

    auto hist = jintarray_to_u32(env, moves);
    std::string fen = jstring_to_std(env, startFen);

    auto infer_fn = [&](const float* planes, int batch,
                        float* p_out, float* q_out, float* d_out, float* m_out) -> bool {
        size_t bytes = static_cast<size_t>(batch) * 139 * 80 * sizeof(float);
        if (bytes > static_cast<size_t>(buf_cap)) return false;
        std::memcpy(buf_ptr, planes, bytes);
        jboolean ok = env->CallBooleanMethod(callback, infer_mid, static_cast<jint>(batch));
        if (env->ExceptionCheck() || !ok) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return false;
        }
        env->GetFloatArrayRegion(outPol, 0, batch * 7000, p_out);
        env->GetFloatArrayRegion(outQ, 0, batch, q_out);
        env->GetFloatArrayRegion(outD, 0, batch, d_out);
        env->GetFloatArrayRegion(outM, 0, batch, m_out);
        return true;
    };

    auto progress_fn = [&](const SearchSnapshot& snap) {
        const jsize kMaxRows = static_cast<jsize>(std::min<size_t>(snap.moves.size(), 16));
        jintArray jmoves = env->NewIntArray(kMaxRows);
        jintArray jvis = env->NewIntArray(kMaxRows);
        jfloatArray jfrac = env->NewFloatArray(kMaxRows);
        jfloatArray jpri = env->NewFloatArray(kMaxRows);
        jfloatArray jq = env->NewFloatArray(kMaxRows);
        jfloatArray jd = env->NewFloatArray(kMaxRows);
        jfloatArray jw = env->NewFloatArray(kMaxRows);
        jfloatArray jl = env->NewFloatArray(kMaxRows);
        jbooleanArray jmate = env->NewBooleanArray(kMaxRows);
        jobjectArray jmarks = env->NewObjectArray(kMaxRows, str_cls, nullptr);
        jobjectArray jpvs = env->NewObjectArray(kMaxRows, str_cls, nullptr);

        std::vector<jint> vmoves(kMaxRows), vvis(kMaxRows);
        std::vector<jfloat> vfrac(kMaxRows), vpri(kMaxRows), vq(kMaxRows), vd(kMaxRows), vw(kMaxRows), vl(kMaxRows);
        std::vector<jboolean> vmate(kMaxRows);

        for (jsize i = 0; i < kMaxRows; ++i) {
            const MoveStat& st = snap.moves[static_cast<size_t>(i)];
            vmoves[i] = static_cast<jint>(st.move);
            vvis[i] = static_cast<jint>(st.visits);
            vfrac[i] = static_cast<jfloat>(st.frac);
            vpri[i] = static_cast<jfloat>(st.prior);
            vq[i] = static_cast<jfloat>(st.q);
            vd[i] = static_cast<jfloat>(st.d);
            vw[i] = static_cast<jfloat>(st.w);
            vl[i] = static_cast<jfloat>(st.l);
            vmate[i] = st.mate ? JNI_TRUE : JNI_FALSE;

            jstring mk = env->NewStringUTF(st.move_mark.c_str());
            jstring pv = env->NewStringUTF(st.pv_text.c_str());
            env->SetObjectArrayElement(jmarks, i, mk);
            env->SetObjectArrayElement(jpvs, i, pv);
            env->DeleteLocalRef(mk);
            env->DeleteLocalRef(pv);
        }

        if (kMaxRows > 0) {
            env->SetIntArrayRegion(jmoves, 0, kMaxRows, vmoves.data());
            env->SetIntArrayRegion(jvis, 0, kMaxRows, vvis.data());
            env->SetFloatArrayRegion(jfrac, 0, kMaxRows, vfrac.data());
            env->SetFloatArrayRegion(jpri, 0, kMaxRows, vpri.data());
            env->SetFloatArrayRegion(jq, 0, kMaxRows, vq.data());
            env->SetFloatArrayRegion(jd, 0, kMaxRows, vd.data());
            env->SetFloatArrayRegion(jw, 0, kMaxRows, vw.data());
            env->SetFloatArrayRegion(jl, 0, kMaxRows, vl.data());
            env->SetBooleanArrayRegion(jmate, 0, kMaxRows, vmate.data());
        }

        env->CallVoidMethod(
            callback, snap_mid,
            snap.game_over ? JNI_TRUE : JNI_FALSE,
            static_cast<jfloat>(snap.result),
            static_cast<jint>(snap.stm),
            static_cast<jint>(snap.sims),
            static_cast<jdouble>(snap.root_q),
            static_cast<jdouble>(snap.root_d),
            static_cast<jint>(snap.reused),
            static_cast<jint>(snap.merges),
            snap.finished ? JNI_TRUE : JNI_FALSE,
            jmoves, jvis, jfrac, jpri, jq, jd, jw, jl, jmate, jmarks, jpvs);

        env->DeleteLocalRef(jmoves);
        env->DeleteLocalRef(jvis);
        env->DeleteLocalRef(jfrac);
        env->DeleteLocalRef(jpri);
        env->DeleteLocalRef(jq);
        env->DeleteLocalRef(jd);
        env->DeleteLocalRef(jw);
        env->DeleteLocalRef(jl);
        env->DeleteLocalRef(jmate);
        env->DeleteLocalRef(jmarks);
        env->DeleteLocalRef(jpvs);
    };

    run_mcts_search(*tree, hist, fen, maxSims, batchSize, cpuct, contempt,
                    *stop_flag, infer_fn, progress_fn);
}

}  // extern "C"
