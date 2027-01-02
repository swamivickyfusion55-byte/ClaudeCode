"""gen179.py SRC_DIR OUT.kt: the app's 3D choice functions, verbatim from PhoenixViewModel.kt, printing what each choice sends."""
import re, sys
src = open(sys.argv[1] + "/PhoenixViewModel.kt").read()
def line(start): return next(l for l in src.split("\n") if l.strip().startswith(start))
i = src.index("    private fun effect3dKey("); j = src.index("\n    }\n", i) + 7
c = src.index("val EFFECT_3D_CHOICES"); choices = src[c:src.index("\n        const val MAX_SPACES", c)]
open(sys.argv[2], "w").write("object V {\n" + choices + "\n" + line("fun effect3dMoves") + "\n" + line("fun effect3dGlasses") + "\n" + src[i:j].replace("private fun", "fun") +
    '}\nfun main() { for (c in V.EFFECT_3D_CHOICES) println("$c|${V.effect3dKey(c) ?: "-"}|${V.effect3dMoves(c)}|${V.effect3dGlasses(c)}") }\n')
