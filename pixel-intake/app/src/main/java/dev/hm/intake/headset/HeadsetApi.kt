package dev.hm.intake.headset

import dev.hm.intake.shelf.Ids
import dev.hm.intake.shelf.LocalShelf
import org.json.JSONArray
import org.json.JSONObject

/**
 * The headset routes the phone serves (PHONE_CLOUD_JOBS.md §9.7 = REMOTE_AND_HEADSET.md §11 headset scope, plus
 * /v1/pair), ported from dancecap/intake_server/classes.py. Pure: request in, response out.
 */
class HeadsetApi(
    private val shelf: LocalShelf,
    private val registry: HeadsetRegistry,
    private val pairing: PairingWindow,
    private val identity: () -> PhoneIdentity,
    private val nowS: () -> Long = { System.currentTimeMillis() / 1000 },
    private val onPaired: (String) -> Unit = {},
) {
    private val json = mapOf("Content-Type" to "application/json")

    private fun ok(o: JSONObject, status: Int = 200) = HttpResp(status, json, o.toString().toByteArray())
    private fun err(status: Int, code: String, msg: String) = HttpResp(status, json, MiniHttpServer.err(code, msg))

    fun handle(r: HttpReq): HttpResp {
        val p = r.path
        return try {
            when {
                p == "/v1/health" -> if (r.method == "GET" || r.method == "HEAD") ok(JSONObject().put("ok", true).put("version", 1)
                    .put("server", "classcap").put("phone_id", identity().phoneId).put("server_time", nowS())) else err(405, "method", "GET only")
                p == "/v1/pair" -> if (r.method == "POST") pair(r) else err(405, "method", "POST only")
                p.startsWith("/v1/headset/") -> authed(r)
                else -> err(404, "not_found", "no such route")
            }
        } catch (e: org.json.JSONException) {
            err(400, "bad_json", "body is not valid JSON")
        }
    }

    private fun body(r: HttpReq): JSONObject = if (r.body.isEmpty()) JSONObject() else JSONObject(String(r.body, Charsets.UTF_8))

    private fun pair(r: HttpReq): HttpResp {
        val d = body(r)
        val headset = d.optString("headset")
        if (!HeadsetRegistry.NAME_RE.matches(headset)) return err(400, "invalid", "headset: ^[a-z0-9][a-z0-9_-]{0,31}$")
        return when (pairing.attempt(d.optString("code"))) {
            PairingWindow.Result.OK -> {
                val token = registry.pair(headset)
                val h = registry.value[headset]!!
                registry.report(headset, h.installed, h.freeBytes, d.optString("app_version").take(64).ifEmpty { null })
                onPaired(headset)
                val id = identity()
                ok(JSONObject().put("token", token).put("headset", headset).put("tier", h.tier).put("phone_id", id.phoneId).put("spki_sha256", id.spkiSha256))
            }
            PairingWindow.Result.BAD_CODE -> err(401, "bad_code", "wrong code")
            PairingWindow.Result.EXPIRED -> err(410, "expired", "no pairing window open: start pairing on the phone")
            PairingWindow.Result.TOO_MANY -> err(429, "too_many", "too many wrong codes: start pairing again on the phone")
        }
    }

    private fun authed(r: HttpReq): HttpResp {
        val auth = r.header("authorization") ?: ""
        val tok = if (auth.startsWith("Bearer ", ignoreCase = true)) auth.substring(7).trim() else null
        val h = registry.byToken(tok) ?: return err(401, "unauthorized", "missing, wrong or revoked token")
        registry.touch(h.name)
        val rest = r.path.removePrefix("/v1/headset/")
        return when {
            rest == "catalog" && r.method == "GET" -> catalog(h)
            rest.startsWith("manifest/") && r.method == "GET" -> {
                val parts = rest.removePrefix("manifest/").split('/')
                if (parts.size != 2) err(404, "not_found", "no such route") else manifest(h, parts[0], parts[1])
            }
            rest.startsWith("blob/") && (r.method == "GET" || r.method == "HEAD") -> blob(h, rest.removePrefix("blob/"), r.header("range"))
            rest == "want" && r.method == "POST" -> want(h, body(r))
            rest == "report" && r.method == "POST" -> report(h, body(r))
            rest in setOf("catalog", "want", "report") || rest.startsWith("manifest/") || rest.startsWith("blob/") -> err(405, "method", "method not allowed")
            else -> err(404, "not_found", "no such route")
        }
    }

    private fun catalog(h: PairedHeadset): HttpResp {
        val cur = registry.value[h.name] ?: h
        val arr = JSONArray()
        shelf.catalogFor(h.tier).toSortedMap().forEach { (cid, e) ->
            arr.put(JSONObject().put("class_id", cid).put("version", e.version).put("title", e.title.ifEmpty { cid })
                .put("subtitle", e.subtitle).put("capture", e.capture).put("bytes", e.bytes).put("wanted", cid in cur.wanted)
                .put("manifest_sha256", e.manifestSha256))
        }
        return ok(JSONObject().put("schema", 1).put("headset", h.name).put("tier", h.tier).put("generated_at", nowS()).put("classes", arr))
    }

    private fun manifest(h: PairedHeadset, cid: String, ver: String): HttpResp {
        val e = if (Ids.CLASS_RE.matches(cid)) shelf.catalogFor(h.tier)[cid] else null
        if (e == null || e.version != ver) return err(404, "not_found", "this version is not on the shelf for this headset")
        val f = shelf.manifestFile(cid, h.tier, ver)
        if (!f.isFile) return err(404, "not_found", "this version is not on the shelf for this headset")
        return HttpResp(200, json, f.readBytes())
    }

    private fun blob(h: PairedHeadset, sha: String, range: String?): HttpResp {
        if (!Ids.BLOB_RE.matches(sha) || sha !in shelf.referencedBlobs(h.tier)) return err(404, "not_found", "no such blob for this headset")
        val f = shelf.blobFile(sha)
        if (!f.isFile) return err(404, "not_found", "no such blob for this headset")
        val size = f.length()
        val base = mapOf("Accept-Ranges" to "bytes", "ETag" to "\"$sha\"")
        var start = 0L
        var end = size - 1
        var status = 200
        val m = range?.trim()?.takeIf { it.isNotEmpty() }?.let { RANGE.matchEntire(it) }
        if (m != null && (m.groupValues[1].isNotEmpty() || m.groupValues[2].isNotEmpty())) {
            val a = m.groupValues[1]; val b = m.groupValues[2]
            if (a.isNotEmpty()) {
                val startVal = a.toLongOrNull() ?: return HttpResp(416, base + ("Content-Range" to "bytes */$size"))
                start = startVal
                if (b.isNotEmpty()) {
                    val bVal = b.toLongOrNull()
                    if (bVal != null && bVal < start) return HttpResp(416, base + ("Content-Range" to "bytes */$size"))
                    end = if (bVal != null) minOf(bVal, size - 1) else size - 1
                } else {
                    end = size - 1
                }
            } else {
                val n = b.toLongOrNull()
                start = if (n == null) 0L else if (n == 0L) size else maxOf(0L, size - n)
                end = size - 1
            }
            if (start >= size)
                return HttpResp(416, base + ("Content-Range" to "bytes */$size"))
            status = 206
        }
        val len = if (size > 0) end - start + 1 else 0
        val hdr = HashMap(base)
        hdr["Content-Type"] = "application/octet-stream"
        if (status == 206) hdr["Content-Range"] = "bytes $start-$end/$size"
        return HttpResp(status, hdr, file = f, offset = start, length = len)
    }

    private fun want(h: PairedHeadset, d: JSONObject): HttpResp {
        val cid = d.optString("class_id")
        val w = d.opt("wanted")
        if (w !is Boolean) return err(422, "invalid", "wanted: true or false")
        if (cid !in shelf.catalogFor(h.tier)) return err(404, "not_found", "this class is not on the shelf")
        registry.setWanted(h.name, cid, w)
        return ok(JSONObject().put("class_id", cid).put("wanted", w))
    }

    private fun report(h: PairedHeadset, d: JSONObject): HttpResp {
        val inst = ArrayList<Installed>()
        val a = d.optJSONArray("installed")
        if (a != null) for (i in 0 until minOf(a.length(), 500)) {
            val x = a.optJSONObject(i) ?: continue
            val c = x.optString("class_id"); val v = x.optString("version")
            if (Ids.CLASS_RE.matches(c) && Ids.VERSION_RE.matches(v)) inst += Installed(c, v)
        }
        val fbRaw = d.opt("free_bytes")
        val fb = (fbRaw as? Number)?.takeIf { fbRaw !is Double && fbRaw !is Float }?.toLong()?.takeIf { it >= 0 }
        registry.report(h.name, inst, fb, d.optString("app_version").take(64).ifEmpty { null })
        return ok(JSONObject())
    }

    companion object {
        val RANGE = Regex("^bytes=(\\d*)-(\\d*)$")
    }
}
