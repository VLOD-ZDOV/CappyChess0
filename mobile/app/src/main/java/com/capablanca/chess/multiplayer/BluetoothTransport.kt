package com.capablanca.chess.multiplayer

import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothServerSocket
import android.bluetooth.BluetoothSocket
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Build
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.util.UUID

@SuppressLint("MissingPermission")
class BluetoothTransport(
    private val context: Context,
    private val scope: CoroutineScope,
    private val onState: (ConnectionState, String) -> Unit,
    private val onPeers: (List<PeerEndpoint>) -> Unit,
    private val onMessage: (NetMessage) -> Unit
) : GameTransport {

    companion object {
        val APP_UUID: UUID = UUID.fromString("7d8f4c10-2e3b-4a91-9b55-6c4d1e2f3001")
        const val SERVICE_NAME = "CapablancaChess"
    }

    private val adapter: BluetoothAdapter? =
        (context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager)?.adapter

    private var serverSocket: BluetoothServerSocket? = null
    private var socket: BluetoothSocket? = null
    private var writer: BufferedWriter? = null
    private var ioJob: Job? = null
    private val peers = linkedMapOf<String, PeerEndpoint>()
    private var receiverRegistered = false

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context?, intent: Intent?) {
            if (intent?.action == BluetoothDevice.ACTION_FOUND) {
                val dev: BluetoothDevice? = if (Build.VERSION.SDK_INT >= 33) {
                    intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE, BluetoothDevice::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE)
                }
                if (dev != null) {
                    val name = dev.name ?: "Устройство"
                    peers[dev.address] = PeerEndpoint(dev.address, name, dev.address)
                    onPeers(peers.values.toList())
                }
            }
        }
    }

    fun isAvailable(): Boolean = adapter != null
    fun isEnabled(): Boolean = adapter?.isEnabled == true

    fun refreshPaired() {
        val ad = adapter ?: return
        try {
            peers.clear()
            for (d in ad.bondedDevices.orEmpty()) {
                peers[d.address] = PeerEndpoint(d.address, d.name ?: "Без имени", "${d.address} · спарено")
            }
            onPeers(peers.values.toList())
        } catch (_: Throwable) {
        }
    }

    fun startDiscovery() {
        val ad = adapter ?: run {
            onState(ConnectionState.IDLE, "Bluetooth не поддерживается")
            return
        }
        refreshPaired()
        registerReceiver()
        onState(ConnectionState.DISCOVERING, "Сканирование Bluetooth…")
        try {
            if (ad.isDiscovering) ad.cancelDiscovery()
            ad.startDiscovery()
        } catch (t: Throwable) {
            onState(ConnectionState.IDLE, "Ошибка сканирования BT: ${t.message}")
        }
    }

    fun startHost() {
        val ad = adapter ?: run {
            onState(ConnectionState.IDLE, "Bluetooth не поддерживается")
            return
        }
        disconnect()
        onState(ConnectionState.HOSTING, "Ожидание подключения по Bluetooth…")
        ioJob = scope.launch(Dispatchers.IO) {
            try {
                val ss = ad.listenUsingRfcommWithServiceRecord(SERVICE_NAME, APP_UUID)
                serverSocket = ss
                val sock = ss.accept()
                try { ss.close() } catch (_: Throwable) {}
                serverSocket = null
                attachSocket(sock, "Подключён по Bluetooth (${sock.remoteDevice.name ?: sock.remoteDevice.address})")
            } catch (t: Throwable) {
                if (serverSocket != null) {
                    onState(ConnectionState.IDLE, "BT ожидание прервано: ${t.message}")
                }
            }
        }
    }

    fun connectTo(address: String) {
        val ad = adapter ?: return
        disconnect()
        onState(ConnectionState.CONNECTING, "Подключение по Bluetooth…")
        ioJob = scope.launch(Dispatchers.IO) {
            try {
                if (ad.isDiscovering) ad.cancelDiscovery()
                val dev = ad.getRemoteDevice(address)
                val sock = dev.createRfcommSocketToServiceRecord(APP_UUID)
                sock.connect()
                attachSocket(sock, "Подключено по BT к ${dev.name ?: address}")
            } catch (t: Throwable) {
                onState(ConnectionState.IDLE, "Ошибка BT подключения: ${t.message}")
            }
        }
    }

    private suspend fun attachSocket(sock: BluetoothSocket, status: String) {
        socket = sock
        writer = BufferedWriter(OutputStreamWriter(sock.outputStream, Charsets.UTF_8))
        onState(ConnectionState.CONNECTED, status)
        val reader = BufferedReader(InputStreamReader(sock.inputStream, Charsets.UTF_8))
        while (true) {
            val line = reader.readLine() ?: break
            NetMessage.parse(line)?.let(onMessage)
        }
        onState(ConnectionState.IDLE, "Bluetooth соединение закрыто")
    }

    override fun send(msg: NetMessage) {
        val line = msg.toJsonLine()
        scope.launch(Dispatchers.IO) {
            try {
                writer?.apply {
                    write(line)
                    flush()
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun registerReceiver() {
        if (receiverRegistered) return
        context.registerReceiver(receiver, IntentFilter(BluetoothDevice.ACTION_FOUND))
        receiverRegistered = true
    }

    override fun disconnect() {
        try { adapter?.cancelDiscovery() } catch (_: Throwable) {}
        if (receiverRegistered) {
            try { context.unregisterReceiver(receiver) } catch (_: Throwable) {}
            receiverRegistered = false
        }
        try { writer?.close() } catch (_: Throwable) {}
        writer = null
        try { socket?.close() } catch (_: Throwable) {}
        socket = null
        try { serverSocket?.close() } catch (_: Throwable) {}
        serverSocket = null
        ioJob?.cancel()
        ioJob = null
    }
}
