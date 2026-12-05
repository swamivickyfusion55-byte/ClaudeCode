import java.io.File
import org.json.JSONObject
import org.json.JSONArray
import kotlinx.coroutines.*

// ---- stand-ins for the Android types (signatures as in the SDK) ----
class Uri private constructor(private val s: String) {
    val scheme: String? get() = s.substringBefore(":", "").ifBlank { null }
    val path: String? get() = if (s.startsWith("file://")) s.removePrefix("file://") else null
    override fun toString() = s
    override fun equals(other: Any?) = other is Uri && other.s == s
    override fun hashCode() = s.hashCode()
    companion object { fun parse(s: String) = Uri(s); fun fromFile(f: File) = Uri("file://" + f.absolutePath) }
}
class ContentResolver(val readable: MutableMap<String, ByteArray>) {
    fun openInputStream(u: Uri): java.io.InputStream? = when {
        u.scheme == "file" -> File(u.path!!).takeIf { it.isFile }?.inputStream()
        readable.containsKey(u.toString()) -> readable[u.toString()]!!.inputStream()
        else -> throw java.io.FileNotFoundException(u.toString())
    }
}
class Application(val filesDir: File, val contentResolver: ContentResolver)
class Editor(val m: MutableMap<String, String>) { fun putString(k: String, v: String) = apply { m[k] = v }; fun remove(k: String) = apply { m.remove(k) }; fun apply() {} }
class Prefs { val m = mutableMapOf<String, String>(); fun getString(k: String, d: String?) = m[k] ?: d; fun edit() = Editor(m) }
data class HfSettings(val spaceUrl: String, val endpoint: String, val modelRepo: String, val modelRevision: String)
class Opts { val faceMode = "2 faces"; val durationSec = 360 }

class Vm(val app: Application) {
    companion object {
        const val INPUTS_KEY = "inputs_v1"; const val DEFAULT_ENDPOINT = "phoenix_submit_video"
        val TERMINAL_STATUSES = setOf("Done", "Failed", "Monitoring stopped", "Replaced", "Cancelled")
        /** 1.2.70: card states after which a job's kept inputs are no longer needed ("Monitoring stopped" is the app closing). */
        private val KEPT_INPUTS_DONE = setOf("Done", "Failed", "Replaced", "Lost", "Cancelled", "Canceled", "Expired", "Merged", "Error")
        val continuing: MutableSet<String> = java.util.concurrent.ConcurrentHashMap.newKeySet()
    }
    data class HistoryItem(val id: String, val status: String, val spaceUrl: String = "", val spaceLabel: String = "Space 1")
    fun <T> getApplication(): Application = app
    val prefs = Prefs()
    var selectedVideo: Uri? = null
    var face1: Uri? = null; var face2: Uri? = null; var face3: Uri? = null; var face4: Uri? = null
    var targetRefs = mutableListOf<Uri?>(null, null, null, null)
    var slotSex: List<Int?> = listOf(null, null, null, null)
    var slotFromDetect = listOf(-1, -1, -1, -1)
    var status = ""
    var history = listOf<HistoryItem>()
    val options = Opts()
    val endpoint = ""; val modelRepo = ""; val modelRevision = ""
    val guard = CoroutineExceptionHandler { _, e -> println("guard: $e") }
    val viewModelScope = CoroutineScope(Dispatchers.Unconfined)
    val updates = mutableListOf<String>()
    fun updateHistory(id: String, status: String? = null, eta: String? = null) { updates += "$id:$status:$eta" }
    fun setFace(slot: Int, uri: Uri?) { when (slot) { 1 -> face1 = uri; 2 -> face2 = uri; 3 -> face3 = uri; 4 -> face4 = uri }; saveInputs() }
    var started: Map<String, Any?>? = null
    fun startRemote(uri: Uri, space: HfSettings, label: String, trimStart: Int, trimEnd: Int, faceMode: String, groupId: String?,
                    partIndex: Int, partCount: Int, durationSec: Int, origUri: String?, origStartPct: Int, origEndPct: Int,
                    facesIn: List<Uri?>?, refsIn: List<Uri?>?, sexIn: List<Int?>?, settingsIn: JSONObject?, attemptIn: Int,
                    prevPendingId: String?) {
        started = mapOf("uri" to uri.toString(), "space" to space.spaceUrl, "label" to label, "trim" to "$trimStart-$trimEnd",
            "faceMode" to faceMode, "group" to groupId, "part" to "$partIndex/$partCount", "secs" to durationSec,
            "faces" to facesIn?.map { it?.toString()?.substringAfterLast("/") }, "refs" to refsIn?.map { it?.toString()?.substringAfterLast("/") },
            "sex" to sexIn, "settings" to settingsIn?.toString(), "attempt" to attemptIn, "prev" to prevPendingId)
    }
    private fun copyUriTo(uri: Uri, dest: File): Boolean = runCatching {
        val ok = getApplication<Application>().contentResolver.openInputStream(uri)?.use { i ->
            dest.outputStream().use { o -> i.copyTo(o) }; true
        } ?: false
        ok && dest.length() > 0L
    }.getOrDefault(false)

    // ---- 1.2.68: what is on screen, and jobs not sent yet, kept across the app being closed ------------------------------------
    private var restoringInputs = false
    private fun inputsDir(): File = File(getApplication<Application>().filesDir, "inputs").apply { mkdirs() }
    private fun keptJobsDir(): File = File(getApplication<Application>().filesDir, "pending_jobs").apply { mkdirs() }

    private fun uriReadableNow(u: Uri): Boolean = runCatching {
        if (u.scheme == "file") File(u.path ?: "").let { it.isFile && it.length() > 0L }
        else getApplication<Application>().contentResolver.openInputStream(u)?.use { true } ?: false
    }.getOrDefault(false)

    /** The video, the faces, the Detect pictures and the woman / man tags on screen, saved as they change. */
    private fun saveInputs() {
        if (restoringInputs) return
        runCatching {
            val o = JSONObject()
            o.put("video", selectedVideo?.toString() ?: "")
            o.put("faces", JSONArray().apply { listOf(face1, face2, face3, face4).forEach { put(it?.toString() ?: "") } })
            o.put("refs", JSONArray().apply { targetRefs.forEach { put(it?.toString() ?: "") } })
            o.put("sex", JSONArray().apply { slotSex.forEach { put(it ?: -1) } })
            o.put("from", JSONArray().apply { slotFromDetect.forEach { put(it) } })
            prefs.edit().putString(INPUTS_KEY, o.toString()).apply()
        }
    }

    /** At start: the video, faces, Detect pictures and tags of last time, where they can still be read. */
    private fun restoreInputs() {
        val t = prefs.getString(INPUTS_KEY, null) ?: return
        val o = JSONObject(t)
        fun u(v: String?): Uri? = v?.takeIf { it.isNotBlank() }?.let { Uri.parse(it) }?.takeIf { uriReadableNow(it) }
        restoringInputs = true
        var n = 0
        try {
            u(o.optString("video"))?.let { selectedVideo = it; n++ }
            o.optJSONArray("faces")?.let { a -> for (i in 0 until minOf(4, a.length())) u(a.optString(i))?.let { setFace(i + 1, it); n++ } }
            o.optJSONArray("refs")?.let { a -> for (i in 0 until minOf(4, a.length())) targetRefs[i] = u(a.optString(i)) }
            o.optJSONArray("sex")?.let { a -> slotSex = (0..3).map { i -> a.optInt(i, -1).takeIf { it == 0 || it == 1 } } }
            o.optJSONArray("from")?.let { a -> slotFromDetect = (0..3).map { i -> a.optInt(i, -1) } }
        } finally {
            restoringInputs = false
        }
        // copies no longer in use (replaced, or their slot cleared) are removed
        val inUse = (listOf(face1, face2, face3, face4) + targetRefs).mapNotNull { it?.takeIf { x -> x.scheme == "file" }?.path }.toSet()
        val old = System.currentTimeMillis() - 3_600_000L
        inputsDir().listFiles()?.filter { it.path !in inUse && it.lastModified() < old }?.forEach { runCatching { it.delete() } }
        if (n > 0) status = "Your video and faces are as you left them"
    }

    /** A job's inputs and settings, kept from its start until it is on its Space (then removed). */
    private fun writePendingJob(
        localId: String, uri: Uri, spaceUrl: String, label: String, trimStart: Int, trimEnd: Int, faceMode: String,
        groupId: String?, partIndex: Int, partCount: Int, durationSec: Int, origUri: String?, origStartPct: Int, origEndPct: Int,
        faces: List<Uri?>, refs: List<Uri?>, sexes: List<Int?>, settings: JSONObject?, attempt: Int, hadPatches: Boolean
    ) {
        val dir = File(keptJobsDir(), localId).apply { mkdirs() }
        faces.take(4).forEachIndexed { i, f -> if (f != null) copyUriTo(f, File(dir, "face_${i + 1}.jpg")) }
        refs.take(4).forEachIndexed { i, r -> if (r != null) copyUriTo(r, File(dir, "ref_${i + 1}.jpg")) }
        val o = JSONObject()
            .put("uri", uri.toString()).put("space", spaceUrl).put("label", label)
            .put("trim_start", trimStart).put("trim_end", trimEnd).put("face_mode", faceMode)
            .put("group", groupId ?: "").put("part_index", partIndex).put("part_count", partCount).put("secs", durationSec)
            .put("orig_uri", origUri ?: "").put("orig_start", origStartPct).put("orig_end", origEndPct)
            .put("sex", JSONArray().apply { sexes.take(4).forEach { put(it ?: -1) } })
            .put("attempt", attempt).put("patches", hadPatches)
        if (settings != null) o.put("settings", settings)
        File(dir, "spec.tmp").writeText(o.toString())
        File(dir, "spec.tmp").renameTo(File(dir, "spec.json"))
    }

    /** A job the app was closed on before it reached its Space: started again with what it was started with. False when it
     *  cannot be (nothing kept, the video can no longer be read, marks were painted for it, or it was continued twice). */
    private fun continueInterrupted(
        item: HistoryItem,
        dirName: String = item.id,
        note: String = "The app was closed before it was sent - continued by itself"
    ): Boolean {
        val dir = File(keptJobsDir(), dirName)
        val spec = File(dir, "spec.json").takeIf { it.isFile } ?: return false
        val o = JSONObject(spec.readText())
        if (o.optBoolean("patches", false) || o.optInt("attempt", 0) >= 2) return false
        val uri = Uri.parse(o.optString("uri"))
        if (!uriReadableNow(uri)) return false
        val faces = (1..4).map { i -> File(dir, "face_$i.jpg").takeIf { it.isFile && it.length() > 0L }?.let { Uri.fromFile(it) } }
        if (faces.all { it == null }) return false
        val refs = (1..4).map { i -> File(dir, "ref_$i.jpg").takeIf { it.isFile && it.length() > 0L }?.let { Uri.fromFile(it) } }
        val sex = o.optJSONArray("sex")?.let { a -> (0..3).map { i -> a.optInt(i, -1).takeIf { it == 0 || it == 1 } } }
        val url = o.optString("space").ifBlank { item.spaceUrl }.trim().trimEnd('/')
        if (url.isBlank()) return false
        continuing.add(item.id)
        updateHistory(item.id, status = "Replaced", eta = note)
        viewModelScope.launch(guard) {
            delay(3_000L)                                     // (the screen and the network come up first)
            startRemote(
                uri,
                space = HfSettings(url, endpoint.trim().ifBlank { DEFAULT_ENDPOINT }, modelRepo, modelRevision),
                label = o.optString("label").ifBlank { item.spaceLabel },
                trimStart = o.optInt("trim_start", 0), trimEnd = o.optInt("trim_end", 100),
                faceMode = o.optString("face_mode").ifBlank { options.faceMode },
                groupId = o.optString("group").ifBlank { null },
                partIndex = o.optInt("part_index", 0), partCount = o.optInt("part_count", 1),
                durationSec = o.optInt("secs", options.durationSec),
                origUri = o.optString("orig_uri").ifBlank { null },
                origStartPct = o.optInt("orig_start", -1), origEndPct = o.optInt("orig_end", -1),
                facesIn = faces, refsIn = refs, sexIn = sex,
                settingsIn = o.optJSONObject("settings"),
                attemptIn = o.optInt("attempt", 0) + 1,
                prevPendingId = dirName
            )
            status = "A job the app was closed on before it was sent is being sent again"
        }
        return true
    }

    // ---- 1.2.70: the Space's memory and disk, kept per job; a job lost to a restart says what they were -----------------------
    private val lastHealth = java.util.concurrent.ConcurrentHashMap<String, String>()
    private val healthSavedAt = java.util.concurrent.ConcurrentHashMap<String, Long>()

    /** "memory 15.2 of 16.0 GB, disk 3.1 of 50 GB free" from a status reply's health (Space v11.2.223+), kept for the job. */
    private fun noteHealth(localId: String, h: JSONObject) {
        val used = h.optDouble("mem_used_mb", Double.NaN)
        val lim = h.optDouble("mem_limit_mb", Double.NaN)
        val free = h.optDouble("disk_free_gb", Double.NaN)
        val tot = h.optDouble("disk_total_gb", Double.NaN)
        val parts = mutableListOf<String>()
        if (!used.isNaN()) parts += "memory %.1f%s GB".format(used / 1024.0, if (lim.isNaN()) "" else " of %.1f".format(lim / 1024.0))
        if (!free.isNaN()) parts += "disk %.1f%s GB free".format(free, if (tot.isNaN()) "" else " of %.0f".format(tot))
        if (parts.isEmpty()) return
        var text = parts.joinToString(", ")
        if (!used.isNaN() && !lim.isNaN() && lim > 0 && used >= 0.9 * lim) text += " - nearly out of memory"
        if (!free.isNaN() && free < 3.0) text += " - nearly out of disk"
        lastHealth[localId] = text
        val now = System.currentTimeMillis()
        if (now - (healthSavedAt[localId] ?: 0L) >= 30_000L) {          // (kept across an app restart, written at most every 30 s)
            healthSavedAt[localId] = now
            runCatching { prefs.edit().putString("health_$localId", text).apply() }
        }
    }

    /** " Last seen: memory ... (Space ...)." for a lost job's card, or "" when the Space never sent its health (older Space). */
    private fun lostHealthNote(localId: String): String {
        val t = lastHealth[localId] ?: runCatching { prefs.getString("health_$localId", null) }.getOrNull() ?: return ""
        runCatching { prefs.edit().remove("health_$localId").apply() }
        return " Last seen: $t."
    }

    /** A single video lost when its Space restarted: sent again once, with what it was sent with (its kept inputs and settings). */
    private fun resendLost(item: HistoryItem, jobId: String, seen: String): Boolean {
        val dir = File(keptJobsDir(), item.id)
        if (!File(dir, "spec.json").isFile) return false
        val copy = File(keptJobsDir(), item.id + "-lost")
        copy.deleteRecursively()
        if (!dir.copyRecursively(copy, overwrite = true)) return false          // (this job's own folder goes when it ends)
        // only once: the resent job counts as continued already (attempt 2 is never continued or resent again)
        runCatching {
            val sp = File(copy, "spec.json"); val o = JSONObject(sp.readText())
            if (o.optInt("attempt", 0) < 1) { o.put("attempt", 1); sp.writeText(o.toString()) }
        }
        val ok = continueInterrupted(item, dirName = copy.name,
            note = "The Space restarted and lost job $jobId - sent again by itself.$seen")
        if (!ok) copy.deleteRecursively()
        return ok
    }

    /** The settings a continued job was started with, over today's (the trim, the Detect pictures and the part are its own). */
    private fun overlaySettings(o: JSONObject, kept: JSONObject) {
        val own = setOf("trim_start", "trim_end", "target_refs", "part_index", "part_count", "secs", "patches")
        val it = kept.keys()
        while (it.hasNext()) {
            val k = it.next()
            if (k !in own) o.put(k, kept.get(k))
        }
    }

    /** Kept jobs whose card is gone or finished, older than 2 days, are removed. */
    private fun prunePendingJobs() {
        val old = System.currentTimeMillis() - 2L * 24 * 3600 * 1000
        val open = history.filter { it.status !in TERMINAL_STATUSES }.map { it.id }.toSet()
        keptJobsDir().listFiles()?.filter { it.isDirectory && it.name !in open && it.lastModified() < old }
            ?.forEach { runCatching { it.deleteRecursively() } }
    }

    // test access
    fun save() = saveInputs(); fun restore() = restoreInputs()
    fun write(id: String, uri: Uri, faces: List<Uri?>, refs: List<Uri?>, sex: List<Int?>, settings: JSONObject?, attempt: Int, patches: Boolean) =
        writePendingJob(id, uri, "https://s1.hf.space", "Space 1", 10, 60, "2 faces", "G1", 1, 3, 120, "content://orig", 0, 100,
            faces, refs, sex, settings, attempt, patches)
    fun cont(item: HistoryItem) = continueInterrupted(item)
    fun overlay(o: JSONObject, k: JSONObject) = overlaySettings(o, k)
    fun prune() = prunePendingJobs()
    fun health(id: String, j: JSONObject) = noteHealth(id, j)
    fun lostNote(id: String) = lostHealthNote(id)
    /** resumeOne's finally (1.2.70), verbatim apart from the item. */
    fun resumeEnded(item: HistoryItem) {
                // 1.2.70: a resumed job that really ended drops its kept inputs (a lost one was copied first); not on app close
                val st = history.firstOrNull { it.id == item.id }?.status
                if (st in KEPT_INPUTS_DONE) runCatching { File(keptJobsDir(), item.id).deleteRecursively() }
    }
    fun resend(item: HistoryItem) = resendLost(item, "ABCD1234", lostHealthNote(item.id))
    fun pdir() = keptJobsDir()
}

fun check(name: String, ok: Boolean, extra: Any? = null) { println((if (ok) "PASS " else "FAIL ") + name + (extra?.let { "  [$it]" } ?: "")) }

fun main(): Unit = runBlocking {
    val root = kotlin.io.path.createTempDirectory("vm168").toFile()
    val readable = mutableMapOf("content://video/1" to ByteArray(100) { 1 }, "content://face/a" to ByteArray(50) { 2 }, "content://face/b" to ByteArray(40) { 3 })
    val app = Application(File(root, "files").apply { mkdirs() }, ContentResolver(readable))
    // 1. inputs saved and restored (another Vm = the app opened again)
    val v1 = Vm(app)
    v1.selectedVideo = Uri.parse("content://video/1"); v1.save()
    v1.setFace(1, Uri.parse("content://face/a")); v1.setFace(2, Uri.parse("content://face/b"))
    val ref = File(app.filesDir, "inputs").apply { mkdirs() }.let { File(it, "phoenix_tref1_1").apply { writeBytes(ByteArray(30) { 4 }) } }
    v1.targetRefs[0] = Uri.fromFile(ref); v1.slotSex = listOf(0, 1, null, null); v1.slotFromDetect = listOf(0, 1, -1, -1); v1.save()
    val v2 = Vm(app); v2.prefs.m.putAll(v1.prefs.m); v2.restore()
    check("video, both faces, the Detect picture, the tags and the slot links come back", v2.selectedVideo.toString() == "content://video/1" &&
        v2.face1.toString() == "content://face/a" && v2.face2.toString() == "content://face/b" && v2.face3 == null &&
        v2.targetRefs[0] == Uri.fromFile(ref) && v2.slotSex == listOf(0, 1, null, null) && v2.slotFromDetect == listOf(0, 1, -1, -1), v2.status)
    check("restoring does not overwrite what is saved half way (setFace during restore saves nothing)", v2.prefs.m["inputs_v1"] == v1.prefs.m["inputs_v1"])
    // a face that can no longer be read is left out, the rest comes back
    readable.remove("content://face/b")
    val v3 = Vm(app); v3.prefs.m.putAll(v1.prefs.m); v3.restore()
    check("a face no longer readable is left out; the others come back", v3.face1 != null && v3.face2 == null && v3.selectedVideo != null)
    val v4 = Vm(app); v4.restore()
    check("nothing saved: nothing restored, no crash", v4.selectedVideo == null && v4.face1 == null)
    // 2. a job kept, then continued
    val settings = JSONObject().put("quality", "Ultra").put("effect_3d", "look_depth").put("trim_start", 10).put("target_refs", JSONArray())
    v1.write("JOB-1", Uri.parse("content://video/1"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(Uri.fromFile(ref), null, null, null),
        listOf(0, 1, null, null), settings, 0, false)
    val d = File(v1.pdir(), "JOB-1")
    check("the job's spec and the copies of its face and Detect picture are kept", File(d, "spec.json").isFile && File(d, "face_1.jpg").length() == 50L &&
        File(d, "ref_1.jpg").length() == 30L && !File(d, "face_2.jpg").exists(), d.list()?.sorted())
    val v5 = Vm(app); v5.history = listOf(Vm.HistoryItem("JOB-1", "Uploading video", "https://s1.hf.space"))
    val ok = v5.cont(v5.history[0]); delay(3_500)
    val st = v5.started
    check("continued: the same video, Space, trim, part, face, Detect picture, tags and settings; attempt 1; replaces JOB-1",
        ok && st != null && st["uri"] == "content://video/1" && st["space"] == "https://s1.hf.space" && st["trim"] == "10-60" &&
        st["group"] == "G1" && st["part"] == "1/3" && st["secs"] == 120 && (st["faces"] as List<*>)[0] == "face_1.jpg" &&
        (st["refs"] as List<*>)[0] == "ref_1.jpg" && st["sex"] == listOf(0, 1, null, null) && st["attempt"] == 1 && st["prev"] == "JOB-1" &&
        JSONObject(st["settings"] as String).getString("effect_3d") == "look_depth", st)
    check("the old card is marked Replaced", v5.updates.any { it.startsWith("JOB-1:Replaced") }, v5.updates)
    // 3. not continued: painted marks / twice already / video gone / nothing kept
    v1.write("JOB-2", Uri.parse("content://video/1"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(null, null, null, null), listOf(null, null, null, null), settings, 0, true)
    v1.write("JOB-3", Uri.parse("content://video/1"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(null, null, null, null), listOf(null, null, null, null), settings, 2, false)
    v1.write("JOB-4", Uri.parse("content://video/gone"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(null, null, null, null), listOf(null, null, null, null), settings, 0, false)
    val v6 = Vm(app)
    check("not continued: a job with painted marks, one continued twice, one whose video is gone, one with nothing kept",
        !v6.cont(Vm.HistoryItem("JOB-2", "Uploading video")) && !v6.cont(Vm.HistoryItem("JOB-3", "Uploading video")) &&
        !v6.cont(Vm.HistoryItem("JOB-4", "Uploading video")) && !v6.cont(Vm.HistoryItem("JOB-9", "Uploading video")))
    // 4. settings laid over: the job's own trim / refs / part stay today's
    val now = JSONObject().put("quality", "Fast").put("trim_start", 3).put("target_refs", JSONArray().put("srv/ref1")).put("part_index", 2)
    v1.overlay(now, JSONObject().put("quality", "Ultra").put("effect_3d", "popout").put("trim_start", 10).put("target_refs", JSONArray()).put("part_index", 0))
    check("overlay: quality and 3D from the kept settings; trim, Detect pictures and part from today's", now.getString("quality") == "Ultra" &&
        now.getString("effect_3d") == "popout" && now.getInt("trim_start") == 3 && now.getJSONArray("target_refs").length() == 1 && now.getInt("part_index") == 2, now)
    // 5. pruning: old dirs of finished / absent cards go; an open card's stays
    for (id in listOf("JOB-2", "JOB-3", "JOB-4")) File(v1.pdir(), id).setLastModified(System.currentTimeMillis() - 3L * 24 * 3600 * 1000)
    val v7 = Vm(app); v7.history = listOf(Vm.HistoryItem("JOB-3", "Uploading video"), Vm.HistoryItem("JOB-2", "Failed")); v7.prune()
    check("prune: kept for an open card (JOB-3), removed for a finished (JOB-2) or absent (JOB-4) one, new ones kept",
        File(v1.pdir(), "JOB-3").isDirectory && !File(v1.pdir(), "JOB-2").exists() && !File(v1.pdir(), "JOB-4").exists() && File(v1.pdir(), "JOB-1").isDirectory)
    // 1.2.70: the Space's health, and a lost single video sent again
    val v8 = Vm(app)
    v8.health("JOB-H", JSONObject().put("mem_used_mb", 15565).put("mem_limit_mb", 16384).put("disk_free_gb", 2.4).put("disk_total_gb", 50.0))
    val note = v8.lostNote("JOB-H")
    check("lost note: memory and disk, both flagged nearly out", note == " Last seen: memory 15.2 of 16.0 GB, disk 2.4 of 50 GB free - nearly out of memory - nearly out of disk.", note)
    val v9 = Vm(app); v9.prefs.m.putAll(v8.prefs.m)
    check("the reading survives an app restart (prefs), and is removed once used", Vm(app).let { it.prefs.m.putAll(v8.prefs.m); it.lostNote("JOB-H") } == "")
    v8.health("JOB-K", JSONObject().put("mem_used_mb", 4300).put("mem_limit_mb", 16384).put("disk_free_gb", 31.0).put("disk_total_gb", 50.0))
    val v10 = Vm(app); v10.prefs.m.putAll(v8.prefs.m)
    check("after an app restart the saved reading is used; an ordinary one has no warning", v10.lostNote("JOB-K") == " Last seen: memory 4.2 of 16.0 GB, disk 31.0 of 50 GB free.", v10.prefs.m)
    check("an older Space (no health): no note", Vm(app).lostNote("JOB-Z") == "")
    v1.write("JOB-L", Uri.parse("content://video/1"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(null, null, null, null), listOf(1, null, null, null), settings, 0, false)
    val v11 = Vm(app); v11.history = listOf(Vm.HistoryItem("JOB-L", "On server", "https://s1.hf.space"))
    v11.health("JOB-L", JSONObject().put("mem_used_mb", 15800).put("mem_limit_mb", 16384))
    val r = v11.resend(v11.history[0]); delay(3_500)
    val st2 = v11.started
    check("lost single video: sent again from a copy of its kept inputs (its own folder untouched until it ends)", r && st2 != null &&
        st2["prev"] == "JOB-L-lost" && (st2["faces"] as List<*>)[0] == "face_1.jpg" && st2["attempt"] == 2 &&
        File(v1.pdir(), "JOB-L-lost/spec.json").isFile && File(v1.pdir(), "JOB-L/spec.json").isFile, st2)
    check("the lost card says so, with the Space's state", v11.updates.any { it.startsWith("JOB-L:Replaced:The Space restarted and lost job ABCD1234 - sent again by itself. Last seen: memory 15.4 of 16.0 GB - nearly out of memory.") }, v11.updates)
    val v12 = Vm(app)
    check("no kept inputs (a job from an older app): not sent again", !v12.resend(Vm.HistoryItem("JOB-NONE", "On server")))
    // 1.2.70: a resumed job (app reopened while it ran) drops its kept inputs when it really ends - not when the app closes
    for ((sid, stt, keep) in listOf(Triple("JOB-R1", "Monitoring stopped", true), Triple("JOB-R2", "Done", false), Triple("JOB-R3", "Replaced", false), Triple("JOB-R4", "Missing", true))) {
        v1.write(sid, Uri.parse("content://video/1"), listOf(Uri.parse("content://face/a"), null, null, null), listOf(null, null, null, null), listOf(1, null, null, null), settings, 0, false)
        val vr = Vm(app); vr.history = listOf(Vm.HistoryItem(sid, stt, "https://s1.hf.space")); vr.resumeEnded(vr.history[0])
        check("resumed job ending as '$stt': kept inputs " + (if (keep) "kept" else "removed"), File(v1.pdir(), sid).isDirectory == keep)
    }
    // only once: the resent job (attempt 2) is not sent again when it is lost too
    val v13 = Vm(app); v13.history = listOf(Vm.HistoryItem("JOB-L2", "On server", "https://s1.hf.space"))
    File(v1.pdir(), "JOB-L-lost").copyRecursively(File(v1.pdir(), "JOB-L2"), overwrite = true)
    val sp2 = File(v1.pdir(), "JOB-L2/spec.json"); sp2.writeText(JSONObject(sp2.readText()).put("attempt", 2).toString())
    check("a resent video lost again is not sent a second time", !v13.resend(v13.history[0]))
    check("the copy was marked as continued (attempt 1, so the resent job is attempt 2)", JSONObject(File(v1.pdir(), "JOB-L-lost/spec.json").readText()).optInt("attempt") == 1)
    root.deleteRecursively()
}
