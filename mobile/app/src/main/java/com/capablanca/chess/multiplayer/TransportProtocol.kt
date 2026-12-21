package com.capablanca.chess.multiplayer

import org.json.JSONObject

sealed class NetMessage {
    data class Hello(
        val peerName: String,
        val variantId: String,
        val hostPlaysWhite: Boolean,
        val tcBaseSec: Int = 0,
        val tcIncSec: Int = 0
    ) : NetMessage()
    data class Move(
        val uci: String,
        val whiteMs: Long = -1L,
        val blackMs: Long = -1L
    ) : NetMessage()
    data object Resign : NetMessage()
    data object DrawOffer : NetMessage()
    data object DrawAccept : NetMessage()
    data class NewGame(
        val variantId: String,
        val hostPlaysWhite: Boolean,
        val tcBaseSec: Int = 0,
        val tcIncSec: Int = 0
    ) : NetMessage()
    data class Timeout(val loserWhite: Boolean) : NetMessage()

    fun toJsonLine(): String {
        val o = JSONObject()
        when (this) {
            is Hello -> {
                o.put("type", "hello")
                o.put("name", peerName)
                o.put("variant", variantId)
                o.put("hostWhite", hostPlaysWhite)
                o.put("tcBase", tcBaseSec)
                o.put("tcInc", tcIncSec)
            }
            is Move -> {
                o.put("type", "move")
                o.put("uci", uci)
                if (whiteMs >= 0L) o.put("wMs", whiteMs)
                if (blackMs >= 0L) o.put("bMs", blackMs)
            }
            Resign -> o.put("type", "resign")
            DrawOffer -> o.put("type", "draw_offer")
            DrawAccept -> o.put("type", "draw_accept")
            is NewGame -> {
                o.put("type", "new_game")
                o.put("variant", variantId)
                o.put("hostWhite", hostPlaysWhite)
                o.put("tcBase", tcBaseSec)
                o.put("tcInc", tcIncSec)
            }
            is Timeout -> {
                o.put("type", "timeout")
                o.put("loserWhite", loserWhite)
            }
        }
        return o.toString() + "\n"
    }

    companion object {
        fun parse(line: String): NetMessage? {
            return try {
                val o = JSONObject(line.trim())
                when (o.optString("type")) {
                    "hello" -> Hello(
                        o.optString("name", "Друг"),
                        o.optString("variant", "capablanca"),
                        o.optBoolean("hostWhite", true),
                        o.optInt("tcBase", 0),
                        o.optInt("tcInc", 0)
                    )
                    "move" -> Move(
                        o.getString("uci"),
                        o.optLong("wMs", -1L),
                        o.optLong("bMs", -1L)
                    )
                    "resign" -> Resign
                    "draw_offer" -> DrawOffer
                    "draw_accept" -> DrawAccept
                    "new_game" -> NewGame(
                        o.optString("variant", "capablanca"),
                        o.optBoolean("hostWhite", true),
                        o.optInt("tcBase", 0),
                        o.optInt("tcInc", 0)
                    )
                    "timeout" -> Timeout(o.optBoolean("loserWhite", true))
                    else -> null
                }
            } catch (_: Throwable) {
                null
            }
        }
    }
}

enum class ConnectionState {
    IDLE,
    HOSTING,
    DISCOVERING,
    CONNECTING,
    CONNECTED
}

data class PeerEndpoint(
    val id: String,
    val label: String,
    val subtitle: String
)

interface GameTransport {
    fun send(msg: NetMessage)
    fun disconnect()
}
