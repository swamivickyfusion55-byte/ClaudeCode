// 1.2.75 test: getVideoAgain / repairDoneWithoutFile (verbatim, stubs for the Android parts) with the real SplitLogic.kt.
import com.swamitech.phoenix.SplitLogic

data class Item(var id: String, var kind: String, var status: String, var uri: String?, var groupId: String?, var partIndex: Int, var partCount: Int, var createdAt: Long,
                var remoteJobId: String? = null, var name: String = "", var spaceLabel: String = "S", var eta: String = "")
class Vm {
    var history = mutableListOf<Item>()
    val parallelJobs = mutableMapOf<String, Boolean>()
    val unmarked = mutableListOf<String>(); val resumed = mutableListOf<String>(); val merges = mutableListOf<String>()
    var status = ""
    fun unmarkSaved(id: String) { unmarked.add(id) }
    fun updateHistory(id: String, status: String? = null, progress: Float? = null, eta: String? = null) { history.first { it.id == id }.apply { if (status != null) this.status = status; if (eta != null) this.eta = eta } }
    fun resumeOne(item: Item) { resumed.add(item.id) }
    fun splitParts() = history.map { SplitLogic.Part(it.id, it.kind, it.status, it.uri, it.groupId, it.partIndex, it.partCount, it.createdAt) }
    // ---- verbatim from PhoenixViewModel.kt (1.2.75) ----
    fun getVideoAgain(localId: String): Boolean {
        val item = history.find { it.id == localId } ?: return false
        val remoteId = item.remoteJobId
        if (item.kind != "Video" || item.status != "Done" || !item.uri.isNullOrBlank() || remoteId.isNullOrBlank()) return false
        if (parallelJobs.containsKey(localId)) return false
        unmarkSaved(remoteId)
        updateHistory(localId, status = "Downloading", progress = 0.96f, eta = "Getting the video again")
        status = "Getting ${item.name} from ${item.spaceLabel} again"
        resumeOne(history.find { it.id == localId } ?: item)
        return true
    }
    fun repairDoneWithoutFile() {
        history.filter { it.kind == "Video" && it.status == "Done" && it.uri.isNullOrBlank() && !it.remoteJobId.isNullOrBlank() }
            .forEach { runCatching { getVideoAgain(it.id) } }
    }
    // the part's download finished: what the app then does (normal path: Done with the file, then maybeAutoMerge)
    fun downloaded(id: String) { history.first { it.id == id }.apply { status = "Done"; uri = "content://v/$id" }
        val plan = SplitLogic.plan(splitParts(), "G"); if (plan.count >= 2 && plan.missing.isEmpty() && !plan.merged) merges.add("G") }
}
var fails = 0
fun check(name: String, ok: Boolean, info: Any? = null) { println((if (ok) "PASS " else "FAIL ") + name + (if (info != null) "  [$info]" else "")); if (!ok) fails++ }
fun p(i: Int, st: String, uri: String?, rid: String? = "J$i", kind: String = "Video") = Item("c$i", kind, st, uri, "G", i, 5, 1000L + i, rid)
fun main() {
    // the user's screenshot: parts 2 and 5 saved (Download button), parts 3 and 4 Done without a file (Delete only); parts 1 and 6.. elsewhere
    val v = Vm(); v.history = mutableListOf(p(0, "Done", "content://v/0"), p(1, "Done", "content://v/1"), p(2, "Done", null), p(3, "Done", ""), p(4, "Done", "content://v/4"))
    val plan0 = SplitLogic.plan(v.splitParts(), "G")
    check("before: the merge waits for the two parts without a file (parts 3 and 4)", plan0.missing == listOf(2, 3), plan0.missing)
    v.repairDoneWithoutFile()
    check("repair: exactly the two cards without a file are fetched again", v.resumed.sorted() == listOf("c2", "c3"), v.resumed)
    check("repair: their 'saved' marks are forgotten (so the download is not skipped)", v.unmarked.sorted() == listOf("J2", "J3"), v.unmarked)
    check("repair: the cards say they are downloading (no longer Done without a file)", v.history[2].status == "Downloading" && v.history[3].status == "Downloading")
    check("repair: cards with a file are not touched", v.history[0].status == "Done" && v.history[1].status == "Done" && v.history[4].status == "Done")
    v.downloaded("c2"); check("one part came down: the merge still waits for the other", v.merges.isEmpty(), v.merges)
    v.downloaded("c3"); check("both came down: the merge is asked (once)", v.merges == listOf("G"), v.merges)
    // what is left alone
    val w = Vm(); w.history = mutableListOf(p(0, "Done", null, rid = null), p(1, "Failed", null), p(2, "Done", null, kind = "Merged"), p(3, "Lost", null), p(4, "Done", null))
    w.parallelJobs["c4"] = true; w.repairDoneWithoutFile()
    check("not fetched: no job id, Failed, a Merged card, Lost, or one already being watched", w.resumed.isEmpty(), w.resumed)
    check("getVideoAgain on a card with a file does nothing", !Vm().apply { history = mutableListOf(p(0, "Done", "content://v/0")) }.getVideoAgain("c0"))
    check("getVideoAgain on an unknown card does nothing", !Vm().getVideoAgain("nope"))
    if (fails > 0) System.exit(1)
}
