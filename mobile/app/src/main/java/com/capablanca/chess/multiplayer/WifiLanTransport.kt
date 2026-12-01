package com.capablanca.chess.multiplayer

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Build
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.Inet4Address
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket

class WifiLanTransport(
    private val context: Context,
    private val scope: CoroutineScope,
    private val onState: (ConnectionState, String) -> Unit,
    private val onPeers: (List<PeerEndpoint>) -> Unit,
    private val onMessage: (NetMessage) -> Unit
) : GameTransport {

    companion object {
        const val SERVICE_TYPE = "_capablanca._tcp."
        const val DEFAULT_PORT = 43821
    }

    private val nsd: NsdManager? = context.getSystemService(Context.NSD_SERVICE) as? NsdManager
    private var serverSocket: ServerSocket? = null
    private var clientSocket: Socket? = null
    private var writer: BufferedWriter? = null
    private var ioJob: Job? = null
    private var registrationListener: NsdManager.RegistrationListener? = null
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private val discovered = linkedMapOf<String, PeerEndpoint>()

    fun startHost() {
        disconnect()
        onState(ConnectionState.HOSTING, "Запуск Wi-Fi комнаты…")
        ioJob = scope.launch(Dispatchers.IO) {
            try {
                val ss = try {
                    ServerSocket(DEFAULT_PORT)
                } catch (_: Throwable) {
                    ServerSocket(0)
                }
                serverSocket = ss
                val port = ss.localPort
                registerNsd(port)
                val ips = localIpv4Addresses().joinToString(", ").ifBlank { "localhost" }
                onState(ConnectionState.HOSTING, "Ждём друга · Wi-Fi: $ips:$port")
                val sock = ss.accept()
                unregisterNsd()
                attachSocket(sock, "Подключён по Wi-Fi (${sock.inetAddress.hostAddress})")
            } catch (t: Throwable) {
                if (serverSocket != null) {
                    onState(ConnectionState.IDLE, "Wi-Fi сервер остановлен: ${t.message ?: "err"}")
                }
            }
        }
    }

    fun startDiscovery() {
        stopDiscovery()
        discovered.clear()
        onPeers(emptyList())
        val mgr = nsd ?: run {
            onState(ConnectionState.IDLE, "NSD недоступен, введите IP вручную")
            return
        }
        onState(ConnectionState.DISCOVERING, "Поиск комнат в Wi-Fi…")
        val dl = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(serviceType: String) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                onState(ConnectionState.IDLE, "Поиск Wi-Fi ошибка ($errorCode)")
            }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {}
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                discovered.remove(serviceInfo.serviceName)
                onPeers(discovered.values.toList())
            }
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (!serviceInfo.serviceType.contains("capablanca")) return
                @Suppress("DEPRECATION")
                mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                    override fun onResolveFailed(si: NsdServiceInfo, errorCode: Int) {}
                    override fun onServiceResolved(si: NsdServiceInfo) {
                        val host = si.host?.hostAddress ?: return
                        val ep = PeerEndpoint(
                            id = "$host:${si.port}",
                            label = si.serviceName,
                            subtitle = "$host:${si.port}"
                        )
                        discovered[si.serviceName] = ep
                        onPeers(discovered.values.toList())
                    }
                })
            }
        }
        discoveryListener = dl
        try {
            mgr.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, dl)
        } catch (t: Throwable) {
            onState(ConnectionState.IDLE, "Ошибка поиска Wi-Fi: ${t.message}")
        }
    }

    fun connectTo(hostPort: String) {
        val parts = hostPort.trim().split(":")
        val host = parts[0]
        val port = parts.getOrNull(1)?.toIntOrNull() ?: DEFAULT_PORT
        if (host.isBlank()) return
        stopDiscovery()
        disconnect()
        onState(ConnectionState.CONNECTING, "Подключение к $host:$port…")
        ioJob = scope.launch(Dispatchers.IO) {
            try {
                val sock = Socket()
                sock.connect(InetSocketAddress(host, port), 6000)
                attachSocket(sock, "Подключено к $host:$port")
            } catch (t: Throwable) {
                onState(ConnectionState.IDLE, "Не удалось подключиться: ${t.message}")
            }
        }
    }

    private suspend fun attachSocket(sock: Socket, status: String) {
        clientSocket = sock
        writer = BufferedWriter(OutputStreamWriter(sock.getOutputStream(), Charsets.UTF_8))
        onState(ConnectionState.CONNECTED, status)
        val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.UTF_8))
        while (true) {
            val line = reader.readLine() ?: break
            NetMessage.parse(line)?.let(onMessage)
        }
        onState(ConnectionState.IDLE, "Соединение по Wi-Fi разорвано")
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

    private fun registerNsd(port: Int) {
        val mgr = nsd ?: return
        val info = NsdServiceInfo().apply {
            serviceName = "Capablanca-${Build.MODEL.take(14)}"
            serviceType = SERVICE_TYPE
            setPort(port)
        }
        val rl = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(nsdServiceInfo: NsdServiceInfo) {}
            override fun onRegistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
            override fun onServiceUnregistered(arg0: NsdServiceInfo) {}
            override fun onUnregistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
        }
        registrationListener = rl
        try {
            mgr.registerService(info, NsdManager.PROTOCOL_DNS_SD, rl)
        } catch (_: Throwable) {
        }
    }

    private fun unregisterNsd() {
        val rl = registrationListener ?: return
        registrationListener = null
        try {
            nsd?.unregisterService(rl)
        } catch (_: Throwable) {
        }
    }

    private fun stopDiscovery() {
        val dl = discoveryListener ?: return
        discoveryListener = null
        try {
            nsd?.stopServiceDiscovery(dl)
        } catch (_: Throwable) {
        }
    }

    override fun disconnect() {
        unregisterNsd()
        stopDiscovery()
        try { writer?.close() } catch (_: Throwable) {}
        writer = null
        try { clientSocket?.close() } catch (_: Throwable) {}
        clientSocket = null
        try { serverSocket?.close() } catch (_: Throwable) {}
        serverSocket = null
        ioJob?.cancel()
        ioJob = null
    }

    fun localIpv4Addresses(): List<String> {
        val out = mutableListOf<String>()
        try {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            while (ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val a = addrs.nextElement()
                    if (a is Inet4Address && !a.isLoopbackAddress) {
                        a.hostAddress?.let(out::add)
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return out
    }
}
