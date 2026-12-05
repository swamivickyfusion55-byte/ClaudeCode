// 1.2.71 stand-in test: the real PhoenixOptions (HfSettings.kt, compiled as is) and, verbatim, the rule that decides what is sent.
import com.swamitech.phoenix.PhoenixOptions

val EFFECT_3D_STRENGTHS = listOf("Subtle", "Normal", "Strong", "Extra strong")
fun effect3dMoves(choice: String) = choice == "Depth motion" || choice == "Pop-out + depth motion" || choice == "Depth look + motion (no bars)"
fun sent(options: PhoenixOptions): Map<String, String> {
    val m = linkedMapOf<String, String>()
    fun put(k: String, v: String) { m[k] = v }
    put("effect_3d_strength", options.effect3dStrength.lowercase())
    put("effect_3d_ai", if (options.effect3dAi && effect3dMoves(options.effect3d)) "on" else "off")
    return m
}
var fails = 0
fun check(name: String, ok: Boolean, info: Any? = null) { println((if (ok) "PASS " else "FAIL ") + name + (if (info != null) "  [$info]" else "")); if (!ok) fails++ }
fun main() {
    val d = PhoenixOptions()
    check("defaults: AI depth off, strength Normal", !d.effect3dAi && d.effect3dStrength == "Normal")
    val o = d.copy(effect3d = "Depth look + motion (no bars)", effect3dStrength = "Extra strong", effect3dAi = true)
    check("Extra strong + AI on a motion effect: sent 'extra strong' and 'on'", sent(o) == mapOf("effect_3d_strength" to "extra strong", "effect_3d_ai" to "on"), sent(o))
    check("AI asked on the depth look without motion: sent 'off'", sent(o.copy(effect3d = "Depth look (no bars)"))["effect_3d_ai"] == "off")
    check("AI asked on pop-out only: sent 'off'", sent(o.copy(effect3d = "Pop-out frame"))["effect_3d_ai"] == "off")
    check("AI on with Depth motion / Pop-out + depth motion: 'on'", listOf("Depth motion", "Pop-out + depth motion").all { sent(o.copy(effect3d = it))["effect_3d_ai"] == "on" })
    check("the strength list ends with Extra strong", EFFECT_3D_STRENGTHS.last() == "Extra strong")
    if (fails > 0) System.exit(1)
}
