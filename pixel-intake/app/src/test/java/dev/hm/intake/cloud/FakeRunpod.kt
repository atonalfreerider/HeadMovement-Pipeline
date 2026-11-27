package dev.hm.intake.cloud

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import org.json.JSONArray
import org.json.JSONObject
import java.net.InetSocketAddress
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/** In-process Runpod REST v2 subset (pods, billing, catalog) for the client and engine tests. */
class FakeRunpod(val key: String = "rpa_testkey123456") : AutoCloseable {
    val pods = ConcurrentHashMap<String, JSONObject>()
    val createBodies = java.util.Collections.synchronizedList(ArrayList<JSONObject>())
    val log = java.util.Collections.synchronizedList(ArrayList<String>())
    /** GPU ids that answer 400 (no stock). */
    val noStock = HashSet<String>()
    /** Next creates: create the pod but answer 503 (lost answer). */
    @Volatile var createThen503 = 0
    @Volatile var create5xxNoPod = 0
    @Volatile var create402 = false
    @Volatile var create429 = 0
    @Volatile var failDeletes = 0
    @Volatile var balance = 50.0
    @Volatile var podCost = 0.42
    @Volatile var pageSize = 100
    val pricePerGpu = mutableMapOf("NVIDIA GeForce RTX 4090" to 0.69, "NVIDIA L40S" to 0.86, "NVIDIA RTX 6000 Ada Generation" to 0.77,
        "NVIDIA RTX A6000" to 0.49, "NVIDIA H100 80GB HBM3" to 2.69, "NVIDIA RTX 5090" to 0.89)
    val stock = mutableMapOf<String, String>().apply { pricePerGpu.keys.forEach { put(it, "HIGH") } }
    private val ids = AtomicInteger()

    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/") { ex -> try { handle(ex) } catch (e: Exception) { e.printStackTrace(); send(ex, 500, "{}") } finally { ex.close() } }
        executor = java.util.concurrent.Executors.newFixedThreadPool(4)
        start()
    }
    val baseUrl = "http://127.0.0.1:${server.address.port}/v2"
    override fun close() = server.stop(0)

    private fun send(ex: HttpExchange, st: Int, body: String, h: Map<String, String> = emptyMap()) {
        h.forEach { (k, v) -> ex.responseHeaders.add(k, v) }
        if (body.isEmpty()) ex.sendResponseHeaders(st, -1) else {
            val b = body.toByteArray(); ex.sendResponseHeaders(st, b.size.toLong()); ex.responseBody.write(b)
        }
    }

    fun addPod(name: String, gpu: String = "NVIDIA GeForce RTX 4090", count: Int = 1, status: String = "RUNNING"): JSONObject {
        val id = "pod" + ids.incrementAndGet()
        val p = JSONObject().put("id", id).put("name", name).put("status", status).put("cost", (pricePerGpu[gpu] ?: 1.0) * count)
            .put("gpu", JSONObject().put("id", gpu).put("count", count)).put("createdAt", "2026-11-26T14:05:01Z").put("image", "img")
        pods[id] = p
        return p
    }

    private fun problem(st: Int, d: String) = JSONObject().put("status", st).put("title", "err").put("detail", d).toString()

    private fun handle(ex: HttpExchange) {
        val m = ex.requestMethod
        val path = ex.requestURI.path.removePrefix("/v2")
        val q = ex.requestURI.rawQuery ?: ""
        log += "$m $path${if (q.isEmpty()) "" else "?$q"}"
        if (ex.requestHeaders.getFirst("Authorization") != "Bearer $key") return send(ex, 401, problem(401, "unauthorized"))
        val body = ex.requestBody.readBytes().toString(Charsets.UTF_8)
        when {
            m == "POST" && path == "/pods" -> {
                val b = JSONObject(body); createBodies += b
                val gpu = b.getJSONObject("gpu").getString("id")
                if (create429 > 0) { create429--; return send(ex, 429, problem(429, "slow down"), mapOf("Retry-After" to "2")) }
                if (create402) return send(ex, 402, problem(402, "balance"))
                if (gpu in noStock) return send(ex, 400, problem(400, "There are no instances currently available"))
                if (create5xxNoPod > 0) { create5xxNoPod--; return send(ex, 502, problem(502, "bad gateway")) }
                val p = addPod(b.getString("name"), gpu, b.getJSONObject("gpu").getInt("count"))
                if (createThen503 > 0) { createThen503--; return send(ex, 503, problem(503, "unavailable")) }
                send(ex, 201, p.toString())
            }
            m == "GET" && path == "/pods" -> {
                val all = pods.values.sortedBy { it.getString("id") }
                val start = Regex("cursor=(\\d+)").find(q)?.groupValues?.get(1)?.toInt() ?: 0
                val page = all.drop(start).take(pageSize)
                val more = start + page.size < all.size
                send(ex, 200, JSONObject().put("pods", JSONArray(page))
                    .put("pagination", JSONObject().put("hasNextPage", more).put("nextCursor", if (more) (start + page.size).toString() else JSONObject.NULL)).toString())
            }
            m == "GET" && path.startsWith("/pods/") -> {
                val p = pods[path.removePrefix("/pods/")] ?: return send(ex, 404, problem(404, "pod not found"))
                send(ex, 200, p.toString())
            }
            m == "DELETE" && path.startsWith("/pods/") -> {
                if (failDeletes > 0) { failDeletes--; return send(ex, 500, problem(500, "oops")) }
                if (pods.remove(path.removePrefix("/pods/")) == null) return send(ex, 404, problem(404, "pod not found"))
                send(ex, 204, "")
            }
            m == "POST" && path.matches(Regex("/pods/[^/]+/action")) -> {
                val id = path.split('/')[2]
                if (JSONObject(body).optString("action") == "terminate") pods.remove(id)
                send(ex, 200, "{}")
            }
            m == "GET" && path == "/billing/balance" -> send(ex, 200, JSONObject().put("balanceAmount", balance).put("billingMode", "PREPAID").toString())
            m == "GET" && path == "/billing/pods" -> {
                val pid = Regex("podId=([^&]+)").find(q)?.groupValues?.get(1)
                send(ex, 200, JSONObject().put("records", JSONArray().put(JSONObject().put("podId", pid).put("totalAmount", podCost))).toString())
            }
            m == "GET" && path == "/catalog/gpus" -> {
                val a = JSONArray()
                pricePerGpu.forEach { (id, p) ->
                    a.put(JSONObject().put("id", id).put("name", id.removePrefix("NVIDIA ")).put("memory", 24)
                        .put("price", JSONObject().put("secure", p).put("community", p * 0.7)).put("maxCount", JSONObject().put("secure", 8))
                        .put("availability", stock[id] ?: "NONE")
                        .put("dataCenters", JSONArray().put(JSONObject().put("id", "EU-RO-1").put("availability", stock[id] ?: "NONE"))
                            .put(JSONObject().put("id", "US-TX-3").put("availability", "HIGH"))))
                }
                send(ex, 200, JSONObject().put("gpus", a).toString())
            }
            else -> send(ex, 404, problem(404, "no route"))
        }
    }
}
