package com.capablanca.chess.multiplayer

import org.json.JSONObject

sealed class NetMessage {
    data class Hello(val peerName: String, val variantId: String, val hostPlaysWhite: Boolean) : NetMessage()
    data class Move(val uci: String) : NetMessage()
    data object Resign : NetMessage()
    data object DrawOffer : NetMessage()
    data object DrawAccept : NetMessage()
    data class NewGame(val variantId: String, val hostPlaysWhite: Boolean) : NetMessage()

    fun toJsonLine(): String {
        val o = JSONObject()
        when (this) {
            is Hello -> {
                o.put("type", "hello")
                o.put("name", peerName)
                o.put("variant", variantId)
                o.put("hostWhite", hostPlaysWhite)
            }
            is Move -> {
                o.put("type", "move")
                o.put("uci", uci)
            }
            Resign -> o.put("type", "resign")
            DrawOffer -> o.put("type", "draw_offer")
            DrawAccept -> o.put("type", "draw_accept")
            is NewGame -> {
                o.put("type", "new_game")
                o.put("variant", variantId)
                o.put("hostWhite", hostPlaysWhite)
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
                        o.optBoolean("hostWhite", true)
                    )
                    "move" -> Move(o.getString("uci"))
                    "resign" -> Resign
                    "draw_offer" -> DrawOffer
                    "draw_accept" -> DrawAccept
                    "new_game" -> NewGame(
                        o.optString("variant", "capablanca"),
                        o.optBoolean("hostWhite", true)
                    )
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
