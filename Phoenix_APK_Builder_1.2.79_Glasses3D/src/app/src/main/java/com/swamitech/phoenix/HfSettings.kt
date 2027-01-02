package com.swamitech.phoenix

data class HfSettings(
    val spaceUrl: String = "",
    val endpoint: String = "",
    val modelRepo: String = "",
    val modelRevision: String = "main"
)

data class PhoenixOptions(
    val durationSec: Int = 360,
    val fps: Int = 30,
    val resolution: String = "1080p (Full HD)",
    val quality: String = "Ultra",
    val enhancer: String = "GPEN + Cinematic",
    val swapEvery: String = "1",
    val detectEvery: String = "1",
    val detectInterval: Int = 4,
    val faceMode: String = "2 faces",
    val enhanceScope: String = "All faces",
    val deviceMode: String = "CPU only",
    val primarySlot: String = "Auto",
    val smoothMotion: String = "Off",
    // 1.2.66: 3D look without glasses (Space v11.2.217+, Ultra only): "None", "Pop-out frame", "Depth motion", "Pop-out + depth motion"
    val effect3d: String = "None",
    // 1.2.68: how strong the 3D effect is (Space v11.2.220+): "Subtle", "Normal", "Strong"
    val effect3dStrength: String = "Normal",
    // 1.2.69: the depth look's background blur (Space v11.2.221+): "None" (sharp), "Light", "Normal"
    val effect3dBlur: String = "Light",
    // 1.2.71: the AI scene depth (Space v11.2.224+, with the motion effects): every object in the background gets its own depth
    val effect3dAi: Boolean = false,
    // 1.2.73: how the 3D moves (Space v11.2.226+, the motion effects): "Sway" (as before) or "Camera orbit (people steady)"
    val effect3dMotion: String = "Sway",
    // 1.2.30: lower-belly clear skin (Space v11.2.110+): every tattoo or mark from below the navel to the waist line removed, skin evened
    val bellyClear: Boolean = false,
    // 1.2.31: the band's length and breadth (Space v11.2.111+), x0.5 - x1.5
    val bellyLength: Float = 1f,
    val bellyWidth: Float = 1f,
    // 1.2.39: shift the band along the body. Positive is up, toward the navel. -0.12 to 0.12.
    val bellyShift: Float = 0f,
    // 1.2.42: the eight corners, in body coordinates, after Preview belly. The job uses this shape.
    val bellyNorm: String = "",
    // 1.2.51: skin tone per replacement slot (Space v11.2.205+): -1 darker .. 0 natural .. +1 brighter, whole body of that person
    val skinTone: List<Float> = listOf(0f, 0f, 0f, 0f),
    val trimStart: Int = 0,
    val trimEnd: Int = 100,
    val password: String = "",
    val splitParts: String = "5 parts",
    val splitSharedSettings: Boolean = true,
    val splitFaceMode1: String = "2 faces",
    val splitFaceMode2: String = "2 faces",
    val splitFaceMode3: String = "2 faces",
    val splitFaceMode4: String = "2 faces",
    val splitFaceMode5: String = "2 faces",
    val splitFaceMode6: String = "2 faces",
    val splitFaceMode7: String = "2 faces",
    val splitFaceMode8: String = "2 faces",
    val splitFaceMode9: String = "2 faces",
    val splitFaceMode10: String = "2 faces",
    val autoMergeSplits: Boolean = true
)
