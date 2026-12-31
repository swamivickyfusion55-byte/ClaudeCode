"""gen.py SRC_DIR OUT.kt: the changed functions of PhoenixViewModel.kt, verbatim, around small stand-ins for the Android parts, with the user's situation played through them."""
import re, sys
src = open(sys.argv[1] + "/PhoenixViewModel.kt").read()
def fn(sig):
    i = src.index(sig); i = src.rindex("\n", 0, i) + 1; j = src.index("{", src.index(sig)); d = 0; k = j
    while True:
        d += (src[k] == "{") - (src[k] == "}")
        if d == 0: break
        k += 1
    return src[i:k + 1].replace("    private fun", "    fun", 1)
F = "\n".join(fn(s) for s in ("private fun checkPartFiles(gid", "fun fetchFileAgain(", "private fun fetchAgainFailed(", "private fun maybeAutoMerge(", "fun downloadToDownloads(", "private fun mergeSplitGroupInner("))
decl = "\n".join(l for l in src.split("\n") if "private val fetchingAgain" in l or "private val notOnSpace" in l or "private val autoMergeTried" in l or "private val mergingGroups" in l)
open(sys.argv[2], "w").write('''@file:Suppress("UNUSED_PARAMETER", "UNUSED_VARIABLE", "MemberVisibilityCanBePrivate")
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
''' + decl + "\n    // ---- verbatim from PhoenixViewModel.kt ----\n" + F + '''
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
''')
