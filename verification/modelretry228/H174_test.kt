// 1.2.74 test: isTransientSpaceError, verbatim from PhoenixViewModel.kt.
fun isTransientSpaceError(why: String): Boolean {
    val m = why.lowercase()
    return listOf("model load failed", "could not download", "any mirror", "http 500", "http 502", "http 503", "http 504",
        "http 429", "too many requests", "temporarily", "try again", "is starting", "is building", "is loading", "still loading").any { it in m }
}
var fails = 0
fun check(name: String, ok: Boolean) { println((if (ok) "PASS " else "FAIL ") + name); if (!ok) fails++ }
fun main() {
    // what a Space answers (Space code: "❌ Model load failed: ...", the download error) - to wait out
    check("Model load failed: Could not download inswapper_128.onnx from any mirror (3 rounds)", isTransientSpaceError("❌ Model load failed: Could not download inswapper_128.onnx from any mirror (3 rounds) - the face swapper cannot run."))
    check("Model load failed (any reason)", isTransientSpaceError("❌ Model load failed: model_file /x should exist"))
    check("HTTP 503 from the Space", isTransientSpaceError("Queue request failed: HTTP 503"))
    check("HTTP 429 too many requests", isTransientSpaceError("HTTP 429 Too Many Requests"))
    check("the Space is starting", isTransientSpaceError("The Space is starting, try again in a moment"))
    // what must fail at once (a fault that waiting does not cure)
    check("Upload at least one replacement face: not retried", !isTransientSpaceError("Upload at least one replacement face"))
    check("Upload a target video: not retried", !isTransientSpaceError("Upload a target video"))
    check("invalid settings: not retried", !isTransientSpaceError("invalid_settings: effect_3d_strength"))
    check("Phoenix returned no job ID: not retried", !isTransientSpaceError("Phoenix returned no job ID"))
    check("Phoenix rejected the job: not retried", !isTransientSpaceError("Phoenix rejected the job"))
    check("job not started (face, video) message: not retried", !isTransientSpaceError("No face found in the replacement photo"))
    check("empty message: not retried", !isTransientSpaceError(""))
    check("upper case is handled", isTransientSpaceError("MODEL LOAD FAILED"))
    check("a long message with the cue late in it", isTransientSpaceError("x".repeat(300) + " could not download " + "y".repeat(50)))
    if (fails > 0) System.exit(1)
}
