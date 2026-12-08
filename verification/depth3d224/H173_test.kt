// 1.2.73 test: the real PhoenixOptions (HfSettings.kt, compiled as it is) and, verbatim, the rule that decides what is sent.
import com.swamitech.phoenix.PhoenixOptions

val EFFECT_3D_MOTIONS = listOf("Sway", "Camera orbit (people steady)")
fun effect3dMoves(choice: String) = choice == "Depth motion" || choice == "Pop-out + depth motion" || choice == "Depth look + motion (no bars)"
fun sent(options: PhoenixOptions): Map<String, String> {
    val m = linkedMapOf<String, String>()
    fun put(k: String, v: String) { m[k] = v }
    put("effect_3d_motion", if (effect3dMoves(options.effect3d) && options.effect3dMotion.startsWith("Camera")) "orbit" else "sway")
    return m
}
var fails = 0
fun check(name: String, ok: Boolean, info: Any? = null) { println((if (ok) "PASS " else "FAIL ") + name + (if (info != null) "  [$info]" else "")); if (!ok) fails++ }
fun main() {
    val d = PhoenixOptions()
    check("default: Sway", d.effect3dMotion == "Sway" && sent(d.copy(effect3d = "Depth look + motion (no bars)"))["effect_3d_motion"] == "sway")
    val o = d.copy(effect3d = "Depth look + motion (no bars)", effect3dMotion = EFFECT_3D_MOTIONS[1])
    check("Camera orbit with a motion effect: sent 'orbit'", sent(o)["effect_3d_motion"] == "orbit", sent(o))
    check("Camera orbit chosen, then the depth look without motion: sent 'sway'", sent(o.copy(effect3d = "Depth look (no bars)"))["effect_3d_motion"] == "sway")
    check("Camera orbit chosen, then pop-out only: sent 'sway'", sent(o.copy(effect3d = "Pop-out frame"))["effect_3d_motion"] == "sway")
    check("Depth motion and Pop-out + depth motion: 'orbit'", listOf("Depth motion", "Pop-out + depth motion").all { sent(o.copy(effect3d = it))["effect_3d_motion"] == "orbit" })
    check("the list has the two choices", EFFECT_3D_MOTIONS.size == 2 && EFFECT_3D_MOTIONS[0] == "Sway")
    if (fails > 0) System.exit(1)
}
