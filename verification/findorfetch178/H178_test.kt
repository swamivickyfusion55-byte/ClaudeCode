@file:Suppress("UNUSED_PARAMETER", "UNUSED_VARIABLE", "MemberVisibilityCanBePrivate")
import com.swamitech.phoenix.SplitLogic
import kotlinx.coroutines.*
import java.io.*
class Uri(val s: String) { override fun toString() = s; companion object { fun parse(s: String?) = Uri(s!!) } }
class ContentValues { fun put(k: String, v: Any?) {} }
class Disk { val files = mutableMapOf<String, ByteArray>() }
class Resolver(val d: Disk) {
    var n = 0; val made = mutableListOf<String>()
    fun insert(u: Uri, v: ContentValues): Uri? { val k = "content://dl/${n++}"; made.add(k); return Uri(k) }
    fun update(u: Uri, v: ContentValues, a: String?, b: Array<String>?) = 1
    fun delete(u: Uri, a: String?, b: Array<String>?): Int { made.remove(u.s); d.files.remove(u.s); return 1 }
    fun openInputStream(u: Uri): InputStream? = ByteArrayInputStream(d.files[u.s] ?: throw IllegalArgumentException("Failed to determine if primary:X is child of primary:Y"))
    fun openOutputStream(u: Uri): OutputStream? = object : ByteArrayOutputStream() { override fun close() { d.files[u.s] = toByteArray() } }
}
class Application { lateinit var contentResolver: Resolver; val cacheDir = File("/tmp") }
object MediaStore { object Downloads { const val DISPLAY_NAME = "a"; const val MIME_TYPE = "b"; const val RELATIVE_PATH = "c"; const val IS_PENDING = "d"; val EXTERNAL_CONTENT_URI = Uri("content://dl") } }
object Environment { const val DIRECTORY_DOWNLOADS = "Download" }
object Build { object VERSION { const val SDK_INT = 34 } }
object Toast { const val LENGTH_LONG = 1; fun makeText(a: Application, m: String, l: Int) = this; fun show() {} }
object VideoConcat { fun concat(a: Application, l: List<Uri>, d: File, p: (Int, Int) -> Unit): Boolean { l.forEach { if (a.contentResolver.d.files[it.s] == null) return false }; return true } }
data class HistoryItem(val id: String, val kind: String, val name: String, val uri: String?, val status: String, val createdAt: Long, val spaceLabel: String = "S", val spaceUrl: String = "https://s",
    val remoteJobId: String? = null, val progress: Float = 0f, val eta: String = "", val groupId: String? = null, val partIndex: Int = 0, val partCount: Int = 1)
class Options(var autoMergeSplits: Boolean = true)
class Vm(val disk: Disk) {
    val MAX_SPACES = 5; val app = Application().also { it.contentResolver = Resolver(disk) }
    @Suppress("UNCHECKED_CAST") fun <T> getApplication(): T = app as T
    val viewModelScope = CoroutineScope(SupervisorJob()); val guard = CoroutineExceptionHandler { _, e -> println("UNCAUGHT " + e) }
    var history = listOf<HistoryItem>(); val parallelJobs = java.util.concurrent.ConcurrentHashMap<String, Boolean>(); var status = ""; var resultUri: Uri? = null; val options = Options(); var farmPercent = 0
    val toasts = mutableListOf<String>(); val resumed = mutableListOf<String>(); val gallery = mutableMapOf<String, String>()
    suspend fun toast(m: String) { toasts.add(m) }
    fun setFarm(a: String, b: Int) {}; fun safeDelete(f: File) {}; fun unmarkSaved(j: String) {}
    fun publishResult(f: File, name: String): Uri { disk.files["content://m/" + name] = ByteArray(1); return Uri("content://m/" + name) }
    fun addHistory(i: HistoryItem) { history = listOf(i) + history }
    fun resumeOne(i: HistoryItem) { if (i.uri.isNullOrBlank()) { resumed.add(i.id); parallelJobs[i.id] = true } }
    fun uriReadable(u: String?) = !u.isNullOrBlank() && disk.files.containsKey(u)
    fun existingVideoUri(n: String): Uri? = gallery[n]?.takeIf { uriReadable(it) }?.let { Uri(it) }
    fun updateHistory(id: String, name: String? = null, uri: String? = null, status: String? = null, progress: Float? = null, eta: String? = null) {
        history = history.map { if (it.id == id) it.copy(name = name ?: it.name, uri = uri ?: it.uri, status = status ?: it.status, eta = eta ?: it.eta) else it } }
    fun splitParts(list: List<HistoryItem> = history) = list.map { SplitLogic.Part(it.id, it.kind, it.status, it.uri, it.groupId, it.partIndex, it.partCount, it.createdAt) }
    fun mergeSplitGroup(g: String?) = mergeSplitGroupInner(g)
    private val fetchingAgain = java.util.concurrent.ConcurrentHashMap<String, String>()
    private val notOnSpace = java.util.Collections.synchronizedSet(mutableSetOf<String>())
    private val mergingGroups = java.util.Collections.synchronizedSet(mutableSetOf<String>())
    private val autoMergeTried = java.util.concurrent.ConcurrentHashMap<String, String>()
    // ---- verbatim from PhoenixViewModel.kt ----
    fun checkPartFiles(gid: String): List<Int> {
        val gone = mutableListOf<Int>()
        // 1.2.78: the newest card of each part is the one the merge uses: an older copy that is gone needs no fetching
        val used = history.filter { it.groupId == gid && it.kind == "Video" && it.status in setOf("Done", "Missing") }
            .groupBy { it.partIndex }.values.mapNotNull { l -> l.maxByOrNull { it.createdAt }?.id }.toSet()
        history.filter { it.groupId == gid && it.kind == "Video" && it.status in setOf("Done", "Missing") && !it.uri.isNullOrBlank() }
            .forEach { h ->
                if (uriReadable(h.uri)) {
                    if (h.status == "Missing") updateHistory(h.id, status = "Done", eta = "Done")
                    return@forEach
                }
                val found = runCatching { existingVideoUri(h.name) }.getOrNull()?.takeIf { uriReadable(it.toString()) }
                if (found != null) {
                    updateHistory(h.id, uri = found.toString(), status = "Done", eta = "Done")
                } else if (h.id !in used || !fetchFileAgain(h.id)) {              // 1.2.78: first from the Space, which keeps it 12 hours
                    updateHistory(h.id, status = "Missing", eta = "File moved or deleted - put it back in Movies/Phoenix, or tap Redo part")
                    gone.add(h.partIndex + 1)
                }
            }
        return gone.distinct().sorted()
    }
    fun fetchFileAgain(localId: String, askAnyway: Boolean = false): Boolean {
        val item = history.find { it.id == localId } ?: return false
        if (fetchingAgain.containsKey(localId)) return true
        val remoteId = item.remoteJobId
        if (item.kind != "Video" || item.status !in setOf("Done", "Missing") || remoteId.isNullOrBlank() || item.spaceUrl.isBlank()) return false
        if (parallelJobs.containsKey(localId) || parallelJobs.size >= MAX_SPACES) return false
        if (askAnyway) notOnSpace.remove(localId) else if (localId in notOnSpace) return false
        if (fetchingAgain.putIfAbsent(localId, item.uri.orEmpty()) != null) return true
        item.groupId?.let { autoMergeTried.remove(it) }                          // the merge that failed for want of this file may run again
        unmarkSaved(remoteId)
        updateHistory(localId, uri = "", status = "Downloading", progress = 0.96f, eta = "Its file is not on this phone - getting it from the Space again")
        status = "Getting ${item.name} from ${item.spaceLabel} again"
        resumeOne(history.find { it.id == localId } ?: item)
        return true
    }
    fun fetchAgainFailed(localId: String) {
        val old = fetchingAgain.remove(localId) ?: return
        notOnSpace.add(localId)
        val part = (history.find { it.id == localId }?.partCount ?: 1) > 1
        updateHistory(localId, uri = old, status = "Missing",
            eta = "Not on this phone, and its Space no longer has it (kept 12 hours). " + if (part) "Tap Redo part" else "Send the video again")
        status = "The Space no longer has this video. " + if (part) "Tap Redo part on its card." else "Send the video again."
    }
    fun maybeAutoMerge(gid: String?) {
        if (!options.autoMergeSplits || gid.isNullOrBlank()) return
        val plan = SplitLogic.plan(splitParts(), gid)
        if (plan.count < 2 || plan.missing.isNotEmpty() || plan.merged) return
        val sig = plan.chosen.joinToString(",") { it.id }
        if (autoMergeTried.put(gid, sig) == sig) return
        mergeSplitGroup(gid)
    }
    fun downloadToDownloads(item: HistoryItem) {
        val sourceUriString = item.uri
        if (sourceUriString.isNullOrBlank()) { status = "No saved file for this job"; return }
        if (Build.VERSION.SDK_INT < 29) {
            status = "Saving to Downloads needs Android 10+. Your video is already in Movies/Phoenix."
            Toast.makeText(getApplication(), "Can't save to Downloads on this Android version — already in Movies/Phoenix", Toast.LENGTH_LONG).show()
            return
        }
        viewModelScope.launch(guard + Dispatchers.IO) {
            try {
                val resolver = getApplication<Application>().contentResolver
                // 1.2.78: the file may have been moved or deleted since (Android's own message for it: "Failed to determine if primary: ...")
                var fromUri: String = sourceUriString
                if (!uriReadable(fromUri)) {
                    val found = runCatching { existingVideoUri(item.name) }.getOrNull()
                    if (found == null) {
                        val asked = fetchFileAgain(item.id, askAnyway = true)
                        if (!asked) updateHistory(item.id, eta = "File moved or deleted on this phone")
                        toast(if (asked) "This file was moved or deleted on the phone. Getting it from the Space again..."
                              else "This file was moved or deleted on the phone, and the Space cannot be asked right now (jobs running?). Try again later.")
                        return@launch
                    }
                    fromUri = found.toString()
                    updateHistory(item.id, uri = fromUri)
                }
                val sourceUri = Uri.parse(fromUri)
                val values = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, item.name)
                    put(MediaStore.Downloads.MIME_TYPE, "video/mp4")
                    put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Phoenix")
                    put(MediaStore.Downloads.IS_PENDING, 1)
                }
                val destUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("Could not create a download entry")
                try {
                    resolver.openInputStream(sourceUri)?.use { input ->
                        resolver.openOutputStream(destUri)?.use { output -> input.copyTo(output) }
                            ?: throw IllegalStateException("Could not write the download")
                    } ?: throw IllegalStateException("Could not read the saved video")
                } catch (e: Throwable) {
                    runCatching { resolver.delete(destUri, null, null) }          // 1.2.78: no half-written entry is left in Downloads
                    throw e
                }
                resolver.update(destUri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
                status = "Saved to Downloads/Phoenix — ${item.name}"
                toast("Downloaded to Downloads/Phoenix: ${item.name}")
            } catch (e: Throwable) {
                val detail = e.message ?: e.javaClass.simpleName
                status = "Download failed: $detail"
                toast("Download failed: $detail")
            }
        }
    }
    fun mergeSplitGroupInner(groupId: String?) {
        val gid = groupId ?: run {
            // say what is missing in the newest split that is not merged yet
            val open = history.mapNotNull { it.groupId }.distinct().map { SplitLogic.plan(splitParts(), it) }
                .firstOrNull { it.count >= 2 && !it.merged }
            status = if (open == null) "No completed split group to merge"
            else "Merge waits for part ${open.missing.joinToString(", ") { (it + 1).toString() }} of ${open.count}. ${open.chosen.size} ready."
            return
        }
        if (!mergingGroups.add(gid)) {
            status = "These parts are being merged already"
            return
        }
        viewModelScope.launch(guard + Dispatchers.IO) {
            try {
                val gone = checkPartFiles(gid)
                val coming = history.filter { it.groupId == gid && fetchingAgain.containsKey(it.id) && it.uri.isNullOrBlank() }.map { it.partIndex + 1 }.distinct().sorted()
                if (coming.isNotEmpty()) {                                       // 1.2.78
                    status = "Part ${coming.joinToString(", ")} is not on this phone any more: getting it from its Space again. " +
                        (if (options.autoMergeSplits) "The merge starts by itself when it is here." else "Tap Merge parts when it is here.") +
                        (if (gone.isNotEmpty()) " Part ${gone.joinToString(", ")} needs Redo part." else "")
                    toast(status)
                    return@launch
                }
                val plan = SplitLogic.plan(splitParts(), gid)
                val n = plan.count
                if (gone.isNotEmpty()) {
                    status = "Part ${gone.joinToString(", ")} of $n is no longer on this phone (moved or deleted). " +
                        "Put it back in Movies/Phoenix, or tap Redo part on its card."
                    return@launch
                }
                if (n < 2 || plan.missing.isNotEmpty()) {
                    status = "Merge waits for part ${plan.missing.joinToString(", ") { (it + 1).toString() }} of $n. ${plan.chosen.size} ready."
                    return@launch
                }
                setFarm("Merge", 90)
                val dest = File(getApplication<Application>().cacheDir, "phoenix_merge_${System.currentTimeMillis()}.mp4")
                val ok = VideoConcat.concat(getApplication(), plan.chosen.map { Uri.parse(it.uri) }, dest) { done, total ->
                    val pct = 90 + ((done * 9) / total.coerceAtLeast(1))
                    setFarm("Merge $done/$total", pct)
                }
                if (!ok) {
                    safeDelete(dest)
                    setFarm("Merge failed", farmPercent)
                    status = "Merge failed - the parts differ (codec or size: were they made with different settings or Space versions?). " +
                        "Save the parts from History and join them in an editor, or redo the odd part."
                    return@launch
                }
                // a merge after a part was redone is a NEW file: the old name would hand back the old merged video
                val name = SplitLogic.mergedName(splitParts(), gid)
                val published = publishResult(dest, name)
                safeDelete(dest)
                resultUri = published
                history.filter { it.groupId == gid && it.kind == "Merged" && it.status == "Done" }
                    .forEach { updateHistory(it.id, status = "Replaced", eta = "Merged again after a part was redone") }
                addHistory(
                    HistoryItem(
                        "MERGE-${System.currentTimeMillis()}", "Merged", name,
                        published.toString(), "Done", System.currentTimeMillis(),
                        "Merged", "", null, 1f, "Done", gid, 0, n
                    )
                )
                setFarm("Merge done", 100)
                status = "Merged $n parts → Movies/Phoenix"
                toast("Merged video saved to Movies/Phoenix")
            } catch (e: Throwable) {
                status = "Merge failed: ${e.message ?: e.javaClass.simpleName}"
            } finally {
                mergingGroups.remove(gid)
            }
        }
    }
    // what resumeOne / pollPhoenixJob do when the Space hands the file over
    fun arrived(id: String) { disk.files["content://v/new$id"] = ByteArray(3); updateHistory(id, uri = "content://v/new$id", status = "Done"); maybeAutoMerge(history.first { it.id == id }.groupId); idle(); parallelJobs.remove(id); fetchingAgain.remove(id) }   // (the real order: the merge is asked first)
    fun noSpace(id: String) { parallelJobs.remove(id); fetchAgainFailed(id) }
    fun idle() = runBlocking { viewModelScope.coroutineContext[Job]!!.children.toList().forEach { it.join() } }
}
var fails = 0
fun check(n: String, ok: Boolean, info: Any? = null) { println((if (ok) "PASS " else "FAIL ") + n + (if (!ok) "  [$info]" else "")); if (!ok) fails++ }
fun setup(vararg gone: Int): Vm { val d = Disk(); val v = Vm(d); v.history = (0..3).map { HistoryItem("c$it", "Video", "Ph_$it.mp4", "content://v/$it", "Done", 1000L + it, remoteJobId = "J$it", groupId = "G", partIndex = it, partCount = 4) }
    (0..3).filter { it !in gone }.forEach { d.files["content://v/$it"] = ByteArray(2) }; return v }
fun merged(v: Vm) = v.history.count { it.kind == "Merged" }
fun main() {
    var v = setup(1); v.maybeAutoMerge("G"); v.idle()
    check("the user's case: part 2's file is gone - the merge asks the Space for it", v.resumed == listOf("c1") && merged(v) == 0, v.resumed)
    check("...says so in plain words", v.status.startsWith("Part 2 is not on this phone any more"), v.status)
    v.mergeSplitGroup("G"); v.idle(); check("...tapping Merge parts again meanwhile does not ask twice", v.resumed.size == 1, v.resumed)
    v.arrived("c1"); v.idle(); check("...it arrives: merged by itself, once", merged(v) == 1, v.status)
    v = setup(1); v.downloadToDownloads(v.history[1]); v.idle()
    check("Download on such a card: fetched again, no Android message", v.resumed == listOf("c1") && v.toasts.single().contains("Getting it from the Space again"), v.toasts)
    check("...no empty entry left in Downloads", v.app.contentResolver.made.isEmpty()); v.arrived("c1"); v.idle(); check("...and then merged", merged(v) == 1, v.status)
    v = setup(1); v.disk.files["content://x"] = ByteArray(1); v.gallery["Ph_1.mp4"] = "content://x"; v.mergeSplitGroup("G"); v.idle()
    check("the file was only moved: found by its name, merged at once, nothing fetched", v.resumed.isEmpty() && merged(v) == 1, v.status)
    v = setup(1); v.mergeSplitGroup("G"); v.idle(); v.noSpace("c1")
    check("the Space no longer has it: the card says Missing, Redo part is the user's choice", v.history[1].status == "Missing" && v.history[1].eta.contains("Tap Redo part") && v.history[1].uri == "content://v/1", v.history[1])
    v.mergeSplitGroup("G"); v.idle(); check("...and it is not asked for again and again", v.resumed.size == 1 && v.status.contains("Part 2 of 4 is no longer"), v.status)
    check("...unless Get video again is tapped", v.fetchFileAgain("c1", askAnyway = true) && v.resumed.size == 2)
    v = setup(1, 2); v.mergeSplitGroup("G"); v.idle(); v.arrived("c1"); v.idle(); check("two parts gone: waits for both", v.resumed == listOf("c1", "c2") && merged(v) == 0, v.resumed); v.arrived("c2"); v.idle(); check("...then merged once", merged(v) == 1, v.status)
    v = setup(); v.downloadToDownloads(v.history[0]); v.idle(); check("a file that is there: downloaded as before", v.toasts.single().startsWith("Downloaded to") && v.app.contentResolver.made.size == 1 && v.resumed.isEmpty(), v.toasts)
    v.maybeAutoMerge("G"); v.idle(); check("all parts there: merged as before", merged(v) == 1, v.status)
    v = setup(1); (1..5).forEach { v.parallelJobs["busy$it"] = true }; v.downloadToDownloads(v.history[1]); v.idle(); check("every Space slot busy: told to try later, card stays", v.resumed.isEmpty() && v.history[1].status == "Done" && v.toasts.single().contains("Try again later"), v.toasts)
    println("$fails failed"); if (fails > 0) System.exit(1)
}
