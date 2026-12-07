// 1.2.72 test: the real SplitLogic.kt (compiled as it is) and, verbatim, maybeAutoMerge / autoMergeSweep and the Done paths' calls.
import com.swamitech.phoenix.SplitLogic

data class Item(var id: String, var kind: String, var status: String, var uri: String?, var groupId: String?, var partIndex: Int, var partCount: Int, var createdAt: Long)
class Opts { var autoMergeSplits = true }

class Vm {
    val options = Opts()
    var history = mutableListOf<Item>()
    val merges = mutableListOf<String>()
    val autoMergeTried = java.util.concurrent.ConcurrentHashMap<String, String>()
    fun splitParts() = history.map { SplitLogic.Part(it.id, it.kind, it.status, it.uri, it.groupId, it.partIndex, it.partCount, it.createdAt) }
    fun mergeSplitGroup(g: String) { merges.add(g) }

    // ---- verbatim from PhoenixViewModel.kt (1.2.72) ----
    private fun maybeAutoMerge(gid: String?) {
        if (!options.autoMergeSplits || gid.isNullOrBlank()) return
        val plan = SplitLogic.plan(splitParts(), gid)
        if (plan.count < 2 || plan.missing.isNotEmpty() || plan.merged) return
        val sig = plan.chosen.joinToString(",") { it.id }
        if (autoMergeTried.put(gid, sig) == sig) return
        mergeSplitGroup(gid)
    }
    private fun autoMergeSweep() {
        val since = System.currentTimeMillis() - 3L * 24 * 3600 * 1000
        history.mapNotNull { it.groupId }.distinct().forEach { gid ->
            val plan = SplitLogic.plan(splitParts(), gid)
            if (plan.chosen.isNotEmpty() && plan.chosen.maxOf { it.createdAt } >= since) maybeAutoMerge(gid)
        }
    }
    // ---- the paths ----
    fun doneAlreadySaved(id: String) { history.first { it.id == id }.apply { status = "Done"; uri = uri ?: "content://v/$id" }; maybeAutoMerge(history.find { it.id == id }?.groupId) }
    fun doneResumeOne(id: String) { history.first { it.id == id }.apply { status = "Done"; uri = uri ?: "content://v/$id" }; maybeAutoMerge(history.first { it.id == id }.groupId) }
    fun sweep() = autoMergeSweep()
}

var fails = 0
fun check(name: String, ok: Boolean, info: Any? = null) { println((if (ok) "PASS " else "FAIL ") + name + (if (info != null) "  [$info]" else "")); if (!ok) fails++ }
fun part(id: String, i: Int, n: Int, st: String, t: Long, g: String = "G") = Item(id, "Video", st, if (st == "Done") "content://v/$id" else null, g, i, n, t)

fun main() {
    val now = System.currentTimeMillis()
    // 1. the last part finishes through the "already saved" path: the merge is asked (before 1.2.72 it was not)
    var v = Vm(); v.history = mutableListOf(part("p0", 0, 3, "Done", now - 300), part("p1", 1, 3, "Done", now - 200), part("p2", 2, 3, "Downloading", now - 100))
    v.doneAlreadySaved("p2")
    check("last part Done by the 'already saved' path: merge asked once", v.merges == listOf("G"), v.merges)
    // 2. same through resumeOne
    v = Vm(); v.history = mutableListOf(part("p0", 0, 2, "Done", now - 300), part("p1", 1, 2, "On server", now - 100))
    v.doneResumeOne("p1")
    check("last part Done when the app is reopened (resumeOne): merge asked", v.merges == listOf("G"), v.merges)
    // 3. not all parts done: nothing
    v = Vm(); v.history = mutableListOf(part("p0", 0, 3, "Done", now - 300), part("p1", 1, 3, "On server", now - 200), part("p2", 2, 3, "Downloading", now - 100))
    v.doneAlreadySaved("p2")
    check("a part still missing: no merge", v.merges.isEmpty(), v.merges)
    // 4. asked twice for the same parts: once (a failed merge is not looped)
    v = Vm(); v.history = mutableListOf(part("p0", 0, 2, "Done", now - 300), part("p1", 1, 2, "Downloading", now - 100))
    v.doneAlreadySaved("p1"); v.doneAlreadySaved("p1"); v.sweep(); v.sweep()
    check("same parts asked again (sweep, second Done): merged once only", v.merges.size == 1, v.merges)
    // 5. a part redone afterwards: a new set, merged again
    v.history.add(part("p1b", 1, 2, "Downloading", now)); v.doneAlreadySaved("p1b")
    check("a part redone afterwards is a new set: merged again", v.merges.size == 2, v.merges)
    // 6. the lost part replaced: old card Replaced, new card Done -> merge with the new one
    v = Vm(); v.history = mutableListOf(part("a0", 0, 2, "Done", now - 500), part("a1", 1, 2, "Replaced", now - 400), part("a1b", 1, 2, "Downloading", now - 100))
    v.doneAlreadySaved("a1b")
    check("lost part replaced by its redo: merged with the redo", v.merges == listOf("G") && SplitLogic.plan(v.splitParts(), "G").chosen.map { it.id } == listOf("a0", "a1b"))
    // 7. the sweep when the app opens: a finished split nobody merged
    v = Vm(); v.history = mutableListOf(part("p0", 0, 2, "Done", now - 3600_000), part("p1", 1, 2, "Done", now - 1800_000))
    v.sweep()
    check("app opened: a split finished while it was away is merged", v.merges == listOf("G"), v.merges)
    // 8. the sweep leaves an old split (older than 3 days) and an already merged one alone
    val old = now - 5L * 24 * 3600 * 1000
    v = Vm(); v.history = mutableListOf(part("o0", 0, 2, "Done", old), part("o1", 1, 2, "Done", old + 1000))
    v.sweep()
    check("a split older than 3 days is not merged by the sweep", v.merges.isEmpty(), v.merges)
    v = Vm(); v.history = mutableListOf(part("p0", 0, 2, "Done", now - 3000), part("p1", 1, 2, "Done", now - 2000), Item("M1", "Merged", "Done", "content://m", "G", 0, 2, now - 1000))
    v.sweep()
    check("an already merged split is not merged again", v.merges.isEmpty(), v.merges)
    // 9. the switch off
    v = Vm(); v.options.autoMergeSplits = false; v.history = mutableListOf(part("p0", 0, 2, "Done", now - 300), part("p1", 1, 2, "Downloading", now - 100))
    v.doneAlreadySaved("p1"); v.sweep()
    check("Auto-merge switched off: nothing is merged by itself", v.merges.isEmpty(), v.merges)
    // 10. two groups: each its own
    v = Vm(); v.history = mutableListOf(part("a0", 0, 2, "Done", now - 300, "A"), part("a1", 1, 2, "Downloading", now - 100, "A"), part("b0", 0, 2, "Done", now - 300, "B"), part("b1", 1, 2, "Done", now - 200, "B"))
    v.doneAlreadySaved("a1")
    check("another group that is complete does not block this one; each group its own", v.merges == listOf("A"), v.merges)
    if (fails > 0) System.exit(1)
}
