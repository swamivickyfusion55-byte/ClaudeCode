package com.swamitech.phoenix

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.platform.LocalConfiguration
import android.content.res.Configuration
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.swamitech.phoenix.ui.ThumbState
import com.swamitech.phoenix.ui.rememberThumb
import java.text.DateFormat
import java.util.Date

/* ----------------------------------------------------------------------- */
/* Modern brand palette — soft, high-contrast, 2026-trendy                  */
/* ----------------------------------------------------------------------- */

// 1.2.58 "Azure": a calm, professional light theme - dark text on light surfaces everywhere, one blue accent.
// (The names are kept so every screen picks the new colours up; "Burgundy" is now the brand blue.)
private val Navy = Color(0xFFFFFFFF)
private val NavyMid = Color(0xFFF3F5F8)
private val Burgundy = Color(0xFF0F6CBD)          // brand primary: azure blue (white text on it: 5.2 : 1)
private val BurgundyLite = Color(0xFF2886DE)      // the lighter end of the button gradient
private val BurgundySoft = Color(0xFFEBF3FC)      // very light blue tint surfaces
private val BurgundyLine = Color(0xFFB4D6FA)      // border of a selected / tinted surface
private val Ember = Color(0xFF2886DE)             // the light end of the badge gradient
private val Gold = Color(0xFF9A6700)              // amber for "selected" (readable on white: 4.9 : 1)
private val Blue = Color(0xFF1F5FAD)
private val Teal = Color(0xFF0B7A75)              // "found" / success accents
private val Page = Color(0xFFF3F5F8)              // light grey canvas
private val Ink = Color(0xFF1B1F24)               // body text: near black (16 : 1 on white)
private val Muted = Color(0xFF4A5361)             // secondary text: dark grey (7.6 : 1 on white)
private val Line = Color(0xFFDCE1E8)              // hairline borders
private val Mist = Color(0xFFF1F4F8)              // quiet field / track background
private val SoftBlue = Color(0xFFEBF3FC)
private val SoftGold = Color(0xFFFFF6E0)
private val SoftGreen = Color(0xFFE9F6EE)
private val SoftRed = Color(0xFFFDECEE)
private val Slate = Color(0xFF263040)             // strong dark text
private val CardShadow = Color(0x0A1B1F24)
private val Lift = Color(0x1F1B2A40)              // soft shadow colour for raised cards
private val GoodGreen = Color(0xFF0B6B3A)         // "live" / "secure" text on light green
private val GoodDot = Color(0xFF1E9E5A)

private val PhoenixColors = lightColorScheme(
    primary = Burgundy,
    onPrimary = Color.White,
    primaryContainer = BurgundySoft,
    onPrimaryContainer = Burgundy,
    secondary = Blue,
    onSecondary = Color.White,
    secondaryContainer = SoftBlue,
    onSecondaryContainer = Blue,
    tertiary = Gold,
    tertiaryContainer = SoftGold,
    background = Page,
    onBackground = Ink,
    surface = Color.White,
    surfaceVariant = BurgundySoft,
    onSurface = Ink,
    onSurfaceVariant = Muted,
    error = Color(0xFFB42318),
    errorContainer = SoftRed,
    outline = Line,
    outlineVariant = Color(0xFFF1F5F9)
)

// 1.2.37: one set of corner radii and a defined type scale for everything that does not set its own
private val PhoenixShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(20.dp),
    extraLarge = RoundedCornerShape(28.dp)
)

private val PhoenixType = Typography(
    titleLarge = TextStyle(fontWeight = FontWeight.Black, fontSize = 20.sp, lineHeight = 26.sp, letterSpacing = (-0.2).sp),
    titleMedium = TextStyle(fontWeight = FontWeight.Bold, fontSize = 16.sp, lineHeight = 22.sp),
    bodyLarge = TextStyle(fontSize = 15.sp, lineHeight = 22.sp),
    bodyMedium = TextStyle(fontSize = 13.5.sp, lineHeight = 19.sp),
    labelLarge = TextStyle(fontWeight = FontWeight.Bold, fontSize = 13.sp, letterSpacing = 0.1.sp)
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { MaterialTheme(colorScheme = PhoenixColors, typography = PhoenixType, shapes = PhoenixShapes) { PhoenixApp() } }
    }

    override fun onStart() {
        super.onStart()
        runCatching {
            androidx.lifecycle.ViewModelProvider(this)[PhoenixViewModel::class.java].onAppForeground()
        }
    }

    override fun onStop() {
        runCatching {
            androidx.lifecycle.ViewModelProvider(this)[PhoenixViewModel::class.java].onAppBackground()
        }
        super.onStop()
    }
}

/* ----------------------------------------------------------------------- */
/* Root                                                                     */
/* ----------------------------------------------------------------------- */

@Composable
private fun PhoenixApp(vm: PhoenixViewModel = viewModel()) {
    val context = LocalContext.current

    fun persist(uri: Uri?) {
        if (uri == null) return
        runCatching {
            context.contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        }
    }

    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectVideo(it)
    }
    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectImage(it)
    }
    val face1 = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectFace(1, it)
    }
    val face2 = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectFace(2, it)
    }
    val face3 = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectFace(3, it)
    }
    val face4 = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        persist(it); vm.selectFace(4, it)
    }
    val facePickers = listOf(face1, face2, face3, face4)

    // Write permission, unlike persist() above which only ever grants read
    // access for source files the app is consuming, not creating.
    val outputFolderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )
            }
            vm.setOutputTree(uri)
        }
    }
    val packPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        uris.forEach { persist(it) }
        vm.choosePackFiles(uris)
    }

    var showConnection by remember { mutableStateOf(false) }
    var showAdvanced by remember { mutableStateOf(false) }
    var token by remember { mutableStateOf("") }
    var showPrivacy by remember { mutableStateOf(false) }

    Box(Modifier.fillMaxSize()) {
    Column(
        Modifier
            .fillMaxSize()
            .background(Brush.verticalGradient(listOf(Color(0xFFFBFCFF), Page)))
            .statusBarsPadding()
    ) {
        Column(
            Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = if (LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE) 8.dp else 12.dp)
                .padding(top = 6.dp, bottom = 16.dp)
                .navigationBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(if (LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE) 6.dp else 12.dp)
        ) {
            ChromeBar(vm)
            if (vm.lastExitNote.isNotBlank()) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0xFFFFF3CD))
                        .padding(10.dp)
                ) {
                    Text(if (vm.safeMode) "Phoenix is in safe mode" else "Phoenix had a problem last time", color = Color(0xFF7A4B00), fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    Text(vm.lastExitNote, color = Color(0xFF7A4B00), fontSize = 11.sp)
                    Row {
                        if (vm.safeMode) {
                            TextButton(onClick = { vm.leaveSafeMode() }) { Text("Resume jobs") }
                        }
                        TextButton(onClick = { vm.dismissLastExitNote() }) { Text("OK") }
                    }
                }
            }
            when (vm.activeTab) {
                "Image" -> ImageWorkspace(vm, imagePicker, facePickers)
                "History" -> HistoryWorkspace(vm)
                else -> VideoWorkspace(vm, videoPicker, facePickers, outputFolderPicker, showAdvanced) {
                    showAdvanced = !showAdvanced
                }
            }
            if (vm.activeTab != "History") {
                ConnectionCard(
                    vm = vm,
                    open = showConnection,
                    toggle = { showConnection = !showConnection },
                    token = token,
                    setToken = { token = it },
                    clearToken = { token = "" },
                    onPickPack = { packPicker.launch(arrayOf("*/*")) }
                )
                PrivacyCard { showPrivacy = true }
            }
        }
    }
    // Patch Removal editor (1.2.27): full screen INSIDE the app's own window (not a dialog window), so the system bars'
    // insets are known and every button stays inside the screen, in portrait and in landscape
    val patchSession = vm.patchSession
    if (vm.patchEditorOpen && patchSession != null) {
        PatchEditorScreen(vm, patchSession)
    }
    }

    if (showPrivacy) {
        AlertDialog(
            onDismissRequest = { showPrivacy = false },
            title = { Text("Privacy & security", fontWeight = FontWeight.Bold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        "Cloud mode sends the selected media and replacement faces to the private Phoenix " +
                            "Space you configured. Your Hugging Face token is encrypted with the Android " +
                            "Keystore and never leaves the device except as a bearer header to your own Space."
                    )
                    Text(
                        "If Android's DNS resolver fails, the app falls back to DNS-over-HTTPS (Cloudflare) " +
                            "to look up your Space's address. That's a hostname lookup only - none of your " +
                            "media or token is included in it."
                    )
                    Text(
                        "Finished results are saved to Movies/Phoenix or Pictures/Phoenix - a public, " +
                            "shared album visible to your Gallery and any app with media access, not private " +
                            "to Phoenix. Uploaded source files and intermediate previews are deleted from the " +
                            "app's own cache as soon as each step no longer needs them; \"Clear cache now\" " +
                            "below removes anything left over from before this cleanup existed."
                    )
                    GhostButton("Clear cache now") { vm.clearLocalCache() }
                }
            },
            confirmButton = { Button({ showPrivacy = false }) { Text("Got it") } }
        )
    }
}

/* ----------------------------------------------------------------------- */
/* Chrome                                                                   */
/* ----------------------------------------------------------------------- */

@Composable
private fun ChromeBar(vm: PhoenixViewModel) {
    val enabled = vm.swapBlockReason == null
    val landscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val shape = RoundedCornerShape(20.dp)
    Column(
        Modifier
            .fillMaxWidth()
            .shadow(6.dp, shape, ambientColor = Lift, spotColor = Lift)
            .clip(shape)
            .background(Color.White)
            .border(1.dp, Line, shape)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(Modifier.fillMaxWidth().height(40.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier
                    .size(30.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(Brush.linearGradient(listOf(Ember, Burgundy))),
                contentAlignment = Alignment.Center
            ) {
                Text("✦", color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.Black)
            }
            if (landscape) {
                Spacer(Modifier.width(8.dp))
                SpaceChipRow(vm, Modifier.weight(1f))
            } else {
                Spacer(Modifier.weight(1f))
            }
            // the three tabs as one segmented control
            Row(
                Modifier.clip(RoundedCornerShape(12.dp)).background(Mist).padding(2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                listOf("Image", "Video", "History").forEach { tab ->
                    val on = vm.activeTab == tab
                    val tabBg by animateColorAsState(if (on) Color.White else Color.Transparent, animationSpec = tween(180), label = "tabBg")
                    Text(
                        tab,
                        color = if (on) Burgundy else Muted,
                        fontSize = 12.sp,
                        fontWeight = if (on) FontWeight.Black else FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .background(tabBg)
                            .clickable { vm.setTab(tab) }
                            .padding(horizontal = 9.dp, vertical = 7.dp)
                    )
                }
            }
            if (vm.activeTab != "History") {
                Spacer(Modifier.width(8.dp))
                Text(
                    "Start",
                    color = if (enabled) Color.White else Color(0xFF94A3B8),
                    fontWeight = FontWeight.Black,
                    fontSize = 13.sp,
                    modifier = Modifier
                        .shadow(if (enabled) 4.dp else 0.dp, RoundedCornerShape(12.dp), ambientColor = Burgundy.copy(alpha = 0.3f), spotColor = Burgundy.copy(alpha = 0.4f))
                        .clip(RoundedCornerShape(12.dp))
                        .background(if (enabled) Brush.horizontalGradient(listOf(Ember, Burgundy)) else Brush.horizontalGradient(listOf(Color(0xFFE9EDF3), Color(0xFFE1E6EE))))
                        .clickable(enabled = enabled) { vm.startProcessing() }
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                )
            }
        }
        if (!landscape && vm.activeTab != "History") {
            SpaceChipRow(vm, Modifier.fillMaxWidth())
        }
        if (vm.activeTab != "History") {
            SplitPartsStrip(vm)
        }
        val pct = when {
            vm.farmPercent > 0 -> vm.farmPercent / 100f
            vm.progress > 0f -> vm.progress
            else -> 0f
        }
        if (pct > 0f || vm.running) {
            LinearProgressIndicator(
                progress = { pct.coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth().height(4.dp).clip(CircleShape),
                color = Burgundy,
                trackColor = Mist
            )
        }
    }
}

@Composable
private fun SplitPartsStrip(vm: PhoenixViewModel) {
    val active = vm.history.filter {
        it.kind == "Video" && it.partCount > 1 && !it.groupId.isNullOrBlank() &&
            it.status !in setOf("Done", "Failed", "Monitoring stopped", "Replaced")
    }
    val gid = active.firstOrNull()?.groupId ?: return
    val parts = vm.history.filter { it.groupId == gid && it.kind == "Video" }.sortedBy { it.partIndex }
    if (parts.isEmpty()) return
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        parts.forEach { part ->
            val pct = (part.progress * 100).toInt().coerceIn(0, 100)
            val done = part.status == "Done"
            val failed = part.status == "Failed"
            val label = when {
                done -> "P${part.partIndex + 1} done"
                failed -> "P${part.partIndex + 1} fail"
                else -> "P${part.partIndex + 1} $pct%"
            }
            Text(
                label,
                color = when {
                    done -> Color(0xFF0F766E)
                    failed -> Burgundy
                    else -> Color(0xFF7C2D12)
                },
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                modifier = Modifier
                    .clip(RoundedCornerShape(9.dp))
                    .background(if (done) Color(0xFFECFDF5) else Color(0xFFFFF7ED))
                    .border(1.dp, if (done) Color(0xFF99F6E4) else Color(0xFFFDBA74), RoundedCornerShape(9.dp))
                    .padding(horizontal = 8.dp, vertical = 3.dp)
            )
        }
    }
}

@Composable
private fun TopBar(vm: PhoenixViewModel) {
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val live = vm.activeJobCount > 0
    Column(
        Modifier
            .fillMaxWidth()
            .background(Color.White)
            .statusBarsPadding()
            .padding(horizontal = 18.dp, vertical = if (isLandscape) 4.dp else 9.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier
                    .size(38.dp)
                    .shadow(9.dp, RoundedCornerShape(12.dp), clip = false)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Brush.linearGradient(listOf(BurgundyLite, Burgundy))),
                contentAlignment = Alignment.Center
            ) {
                Text("✦", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.Black)
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("PHOENIX", color = Ink, fontWeight = FontWeight.Black, fontSize = 17.sp, letterSpacing = 1.1.sp)
                Text("AI face studio", color = Muted, fontSize = 9.5.sp, fontWeight = FontWeight.Medium)
            }

            Box(
                Modifier
                    .clip(RoundedCornerShape(50.dp))
                    .background(if (live) SoftGreen else Mist)
                    .border(1.dp, if (live) Color(0xFF9FD6B4) else Line, RoundedCornerShape(50.dp))
                    .padding(horizontal = 10.dp, vertical = 7.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(7.dp).clip(CircleShape).background(if (live) GoodDot else Color(0xFF8A94A3)))
                    Spacer(Modifier.width(6.dp))
                    Text(if (live) "${vm.activeJobCount} LIVE" else "READY", color = if (live) GoodGreen else Muted, fontSize = 10.sp, fontWeight = FontWeight.Black, letterSpacing = .5.sp)
                }
            }
        }

        // Idle, this card only repeated the space name (already shown in
        // PROCESSING SPACE below) and a static "Ready" message - no
        // information, just height. It earns its place once a job is
        // actually running, when vm.status carries real progress/ETA text.
        if (live || vm.farmPhase.isNotBlank()) {
            Spacer(Modifier.height(7.dp))
            Column(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(15.dp))
                    .background(Mist)
                    .border(1.dp, Line, RoundedCornerShape(15.dp))
                    .padding(horizontal = 12.dp, vertical = 8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(if (vm.hfTokenSet) GoodDot else Gold))
                    Spacer(Modifier.width(9.dp))
                    Column(Modifier.weight(1f)) {
                        Text(
                            vm.farmPhase.ifBlank { vm.spaceLabel },
                            color = Burgundy, fontSize = 10.5.sp, fontWeight = FontWeight.Bold,
                            maxLines = 1, overflow = TextOverflow.Ellipsis
                        )
                        Text(vm.status, color = Ink, fontSize = 11.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                    Text(
                        if (vm.farmPercent > 0) "${vm.farmPercent}%" else if (vm.hfTokenSet) "SECURE" else "SETUP",
                        color = if (vm.farmPercent > 0) Burgundy else if (vm.hfTokenSet) GoodGreen else Gold,
                        fontSize = 12.sp, fontWeight = FontWeight.Black
                    )
                }
                if (vm.farmPercent > 0) {
                    Spacer(Modifier.height(6.dp))
                    LinearProgressIndicator(
                        progress = { (vm.farmPercent / 100f).coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth().height(4.dp).clip(CircleShape),
                        color = Burgundy,
                        trackColor = Line
                    )
                }
            }
        }

        // The per-job progress rows are the single largest pinned consumer
        // (up to 84dp) and they duplicate what the History tab already shows.
        // In landscape the pinned header was taking over half the viewport,
        // so drop them there and keep the one-line status pill above.
        if (!isLandscape) {
            ActiveJobsStrip(vm)
        }
    }
}

/**
 * The status pill above shows one global string, which whichever job's
 * coroutine happens to update last simply overwrites - with real concurrency
 * across up to MAX_SPACES Spaces, that string flickers between unrelated
 * jobs and never gives a stable picture of what's actually running where.
 * This shows every currently-active job's own Space, progress, and ETA at
 * once, visible on every tab (not just History), so multi-Space runs are
 * actually legible instead of a guess.
 */
@Composable
private fun ActiveJobsStrip(vm: PhoenixViewModel) {
    val active = vm.history.filter { it.status !in setOf("Done", "Failed", "Monitoring stopped") }
    if (active.isEmpty()) return
    Column(
        Modifier
            .fillMaxWidth()
            .padding(top = 6.dp)
            .heightIn(max = 84.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        active.take(PhoenixViewModel.MAX_SPACES).forEach { item ->
            Row(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(Mist)
                    .padding(horizontal = 9.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(Modifier.size(6.dp).clip(CircleShape).background(GoodDot))
                Spacer(Modifier.width(7.dp))
                Text(item.spaceLabel, color = Burgundy, fontSize = 10.sp, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(.85f))
                LinearProgressIndicator(progress = { item.progress.coerceIn(0f,1f) }, modifier = Modifier.weight(1.5f).height(4.dp).clip(CircleShape), color = Burgundy, trackColor = Line)
                Spacer(Modifier.width(8.dp))
                Text("${(item.progress * 100).toInt()}%", color = Muted, fontSize = 9.5.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun TabBar(vm: PhoenixViewModel) {
    Row(
        Modifier.fillMaxWidth().background(Page).padding(horizontal = 16.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        listOf("Image" to "▣", "Video" to "▶", "History" to "◷").forEach { (tab, icon) ->
            val selected = vm.activeTab == tab
            val bg by animateColorAsState(if (selected) BurgundySoft else Color.White, animationSpec = tween(180), label = "tabBg")
            val fg by animateColorAsState(if (selected) Burgundy else Muted, animationSpec = tween(180), label = "tabFg")
            Row(
                Modifier
                    .weight(1f)
                    .height(45.dp)
                    .clip(RoundedCornerShape(15.dp))
                    .background(bg)
                    .border(1.dp, if (selected) BurgundyLine else Line, RoundedCornerShape(15.dp))
                    .clickable { vm.setTab(tab) },
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(icon, color = if (selected) Burgundy else Muted, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.width(7.dp))
                Text(tab, color = fg, fontSize = 12.5.sp, fontWeight = if (selected) FontWeight.Bold else FontWeight.SemiBold)
            }
        }
    }
}

/* ----------------------------------------------------------------------- */
/* Workspaces                                                               */
/* ----------------------------------------------------------------------- */

@Composable
private fun VideoWorkspace(
    vm: PhoenixViewModel,
    picker: ActivityResultLauncher<Array<String>>,
    facePickers: List<ActivityResultLauncher<Array<String>>>,
    outputFolderPicker: ActivityResultLauncher<Uri?>,
    advancedOpen: Boolean,
    toggleAdvanced: () -> Unit
) {
    val landscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val previewH = if (landscape) 62.dp else 94.dp

    @Composable
    fun TargetCard() {
        StepCard("01", "Target video", "Scrub the frame right under the picture.", compact = landscape, aside = { SpaceJobReadout(vm) }) {
            MediaDropZone(
                uri = vm.selectedVideo,
                isVideo = true,
                framePercent = vm.framePercent,
                previewHeight = previewH,
                emptyTitle = "Select a video",
                emptyHint = "MP4 / MOV / MKV and other Android-supported formats",
                onPick = { picker.launch(arrayOf("video/*")) },
                onClear = { vm.selectVideo(null) }
            )
            Text(
                "Frame position \u2014 ${vm.framePercent}%",
                color = Slate,
                fontWeight = FontWeight.SemiBold,
                fontSize = if (landscape) 11.sp else 12.5.sp
            )
            Slider(
                value = vm.framePercent.toFloat(),
                onValueChange = { vm.updateFrame(it.toInt()) },
                valueRange = 0f..100f,
                steps = 99,
                enabled = vm.selectedVideo != null
            )
            ActionButton(
                text = if (vm.detectingFrame) "Detecting\u2026" else "Show frame & detect faces",
                enabled = vm.selectedVideo != null && !vm.detectingFrame,
                busy = vm.detectingFrame,
                onClick = { vm.detectFrame() }
            )
            PatchRemovalSection(vm)
        }
    }

    @Composable
    fun DetectCard() {
        StepCard("02", "Detected faces", "The frame you are picking stays above. People found on it appear here.", compact = landscape) {
            vm.detectedFrameUri?.let { PreviewPanel(it, "Annotated frame returned by the Space") }
            ErrorPanel(vm)
            DetectedFacesStrip(vm)
        }
    }

    @Composable
    fun FacesCard() {
        StepCard("03", "Replacement faces", "Up to four source faces. Tap a tile to upload, or capture a detected face.", compact = landscape) {
            FaceSlotGrid(vm, facePickers)
        }
    }

    @Composable
    fun SkinCard() {
        StepCard("04", "Skin tone", "Brighten or darken the chosen people, whole body.", compact = landscape) {
            SkinToneContent(
                vm,
                previewButton = { text, enabled, busy, onClick -> ActionButton(text = text, enabled = enabled, busy = busy, onClick = onClick) },
                resetButton = { text, onClick -> GhostButton(text) { onClick() } },
                empty = { EmptyNote(it) }
            )
        }
    }

    @Composable
    fun QualityCard() {
        StepCard("05", "Output & quality", "Presets cover most cases; open advanced controls for fine tuning.", compact = landscape) {
        PresetButtons(vm)
        Spacer(Modifier.height(4.dp))
        Dropdown("Download quality", listOf("640p (Fast)", "680p", "720p (HD)", "900p (HD+)", "1080p (Full HD)"), vm.options.resolution) { v ->
            vm.updateOptions { it.copy(resolution = v) }
        }
        Dropdown("Quality", listOf("Fast", "Balanced", "Optimized", "Best", "Ultra"), vm.options.quality) { v ->
            vm.updateOptions { it.copy(quality = v) }
        }
        // 1.2.66: the 3D look - offered with Ultra only (Space v11.2.217+)
        if (vm.options.quality == "Ultra") {
            Dropdown("3D effect", PhoenixViewModel.EFFECT_3D_CHOICES, vm.options.effect3d) { v ->
                vm.updateOptions { it.copy(effect3d = v) }
            }
            if (vm.options.effect3d != "None") {
                // 1.2.68: how strong (Space v11.2.220+)
                Dropdown("3D strength", PhoenixViewModel.EFFECT_3D_STRENGTHS, vm.options.effect3dStrength) { v ->
                    vm.updateOptions { it.copy(effect3dStrength = v) }
                }
                if (vm.options.effect3dStrength == "Extra strong" && !PhoenixViewModel.effect3dGlasses(vm.options.effect3d)) {
                    Text(
                        "Extra strong: twice the sway, a slow push in and out, and a wider soft band around the people so the background " +
                            "stretches as gently as with Strong (no ghost shapes). Needs Space v11.2.225 or newer.",
                        color = Muted, fontSize = 11.sp
                    )
                }
                // 1.2.73: how it moves (Space v11.2.226+): the sway as before, or a camera orbit round the people
                if (PhoenixViewModel.effect3dMoves(vm.options.effect3d)) {
                    Dropdown("3D motion", PhoenixViewModel.EFFECT_3D_MOTIONS, vm.options.effect3dMotion) { v ->
                        vm.updateOptions { it.copy(effect3dMotion = v) }
                    }
                    Text(
                        if (vm.options.effect3dMotion.startsWith("Camera"))
                            "Camera orbit: like a camera moving round the people - they stay where they are and only the background slides " +
                                "behind them, sideways, with no push. Needs Space v11.2.226 or newer."
                        else "Sway: the picture sways; the people and the background move against each other (as in the earlier versions).",
                        color = Muted, fontSize = 11.sp
                    )
                }
                // 1.2.71: the AI scene depth, with the effects that move (Space v11.2.224+); 1.2.79: and with 3D glasses
                if (PhoenixViewModel.effect3dMoves(vm.options.effect3d) || PhoenixViewModel.effect3dGlasses(vm.options.effect3d)) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("AI scene depth", color = Slate, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold)
                        Switch(
                            checked = vm.options.effect3dAi,
                            onCheckedChange = { on -> vm.updateOptions { it.copy(effect3dAi = on) } }
                        )
                    }
                    Text(
                        "An AI depth model gives every object its own depth: a table or a chair stands apart from the wall behind it. " +
                            "About 0.3 s more per frame. Needs Space v11.2.225 or newer (224 shows ghost shapes beside the people).",
                        color = Muted, fontSize = 11.sp
                    )
                }
                // 1.2.69: the depth look's background blur (None = sharp; the darkening and the shadow stay)
                if (vm.options.effect3d.startsWith("Depth look")) {
                    Dropdown("Background blur", PhoenixViewModel.EFFECT_3D_BLURS, vm.options.effect3dBlur) { v ->
                        vm.updateOptions { it.copy(effect3dBlur = v) }
                    }
                }
                if (PhoenixViewModel.effect3dGlasses(vm.options.effect3d)) Text(
                    when (vm.options.effect3d) {
                        "3D glasses: red-cyan (any screen)" -> "For red-cyan paper glasses: red lens on the LEFT eye. Works on a phone, a tablet or any screen. " +
                            "Without the glasses the video looks tinted with coloured edges - that is how it should look."
                        "3D glasses: side by side (3D TV / VR)" -> "Two pictures next to each other, for a 3D TV, projector or VR headset. " +
                            "Set the TV or player to 'side by side' if it does not switch by itself. On a phone without a headset you see two pictures."
                        else -> "Two pictures one above the other, for a 3D TV or projector. Set the TV or player to 'top and bottom' " +
                            "if it does not switch by itself."
                    } + " The people stand at the screen and the background lies behind it. Stronger = more depth; if your eyes tire, use Subtle. " +
                        "Added after the swap; needs Space v11.2.256 or newer (an older Space makes an ordinary video).",
                    color = Muted, fontSize = 11.sp
                ) else Text(
                    when (vm.options.effect3d) {
                        "Pop-out frame" -> "Two thin white bars stand over the video; the people are drawn in front of them, so they seem to step out of the screen."
                        "Depth motion" -> "The view sways gently; the people move against the background, as in a 3D scene."
                        "Depth look (no bars)" -> "No lines on the picture: the background a little darker (and softer, as chosen under Background blur), with a faint shadow behind the people, so they stand forward of it."
                        "Depth look + motion (no bars)" -> "The depth look with the gentle sway: the strongest 3D without any lines on the picture."
                        else -> "Both: the gentle sway, and the people stepping in front of the white bars."
                    } + " Added after the swap (a little extra time); needs Space v11.2.217 or newer" +
                        (if (vm.options.effect3d.startsWith("Depth look")) " (v11.2.218 for the depth look)." else "."),
                    color = Muted, fontSize = 11.sp
                )
            }
        }
        Dropdown("Face restoration", listOf("None", "GPEN + Cinematic", "Cinematic (clarity + smooth)", "GFPGAN"), vm.options.enhancer) { v ->
            vm.updateOptions { it.copy(enhancer = v) }
        }
        Text(
            when (vm.options.enhancer) {
                "None" -> "No face restoration: the swapped face as the swap model draws it."
                "GPEN + Cinematic" -> "Restores eyes, lips and skin detail (GPEN, never sharper than the footage), then a subtle glow, HDR and vibrance. About +10 % time."
                "GFPGAN" -> "Heavy restoration. Very slow on these Spaces (3 to 5 times longer). Short clips only."
                else -> "Subtle glow, HDR and vibrance only. Fastest."
            },
            color = Muted, fontSize = 11.5.sp, lineHeight = 16.sp
        )
        Dropdown("Face mode", listOf("1 face (fastest)", "2 faces", "All detected faces"), vm.options.faceMode) { v ->
            vm.updateOptions { it.copy(faceMode = v) }
        }
        Text("Farm across Spaces", fontWeight = FontWeight.SemiBold, color = Slate, fontSize = 12.5.sp)
        Dropdown(
            "Split",
            listOf("Off") + (2..10).map { "$it parts" },
            vm.options.splitParts
        ) { v -> vm.updateOptions { it.copy(splitParts = v) } }
        if (vm.options.splitParts != "Off") {
            if (vm.farmPercent > 0) {
                LinearProgressIndicator(
                    progress = { (vm.farmPercent / 100f).coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                    color = Burgundy,
                    trackColor = Color(0xFFE9EDF3)
                )
                Text("${vm.farmPhase}  ${vm.farmPercent}%", color = Muted, fontSize = 11.5.sp)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(true to "Same settings", false to "Per-part faces").forEach { (shared, label) ->
                    val on = vm.options.splitSharedSettings == shared
                    Box(
                        Modifier
                            .clip(RoundedCornerShape(20.dp))
                            .background(if (on) BurgundySoft else Color(0xFFF3F5F8))
                            .border(1.dp, if (on) BurgundyLine else Line, RoundedCornerShape(20.dp))
                            .clickable { vm.updateOptions { it.copy(splitSharedSettings = shared) } }
                            .padding(horizontal = 12.dp, vertical = 7.dp)
                    ) {
                        Text(label, color = if (on) Burgundy else Slate, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
            if (!vm.options.splitSharedSettings) {
                val n = vm.options.splitParts.substringBefore(" ").toIntOrNull()?.coerceIn(2, 10) ?: 0
                val modes = listOf("1 face (fastest)", "2 faces", "All detected faces")
                for (i in 0 until n) {
                    Dropdown("Part ${i + 1}", modes, vm.splitFaceModeAt(i)) { v -> vm.setSplitFaceMode(i, v) }
                }
            }
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Auto-merge", color = Slate, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold)
                Switch(
                    checked = vm.options.autoMergeSplits,
                    onCheckedChange = { on -> vm.updateOptions { it.copy(autoMergeSplits = on) } }
                )
            }
            Button(
                onClick = { vm.mergeSplitGroup() },
                modifier = Modifier.fillMaxWidth(),
                colors = ButtonDefaults.buttonColors(containerColor = Burgundy),
                shape = RoundedCornerShape(14.dp)
            ) {
                Text("Merge parts now", fontWeight = FontWeight.Bold)
            }
        }

        DisclosureRow(
            label = if (advancedOpen) "Hide advanced controls" else "Advanced controls",
            open = advancedOpen,
            onClick = toggleAdvanced
        )

        if (advancedOpen) {
            Dropdown("Duration", listOf(10, 20, 30, 60, 90, 120, 150, 180, 240, 300, 360).map { "$it sec" }, "${vm.options.durationSec} sec") { v ->
                vm.updateOptions { it.copy(durationSec = v.removeSuffix(" sec").toInt()) }
            }
            Dropdown("FPS", listOf(10, 12, 15, 20, 24, 25, 30, 40, 50, 60).map(Int::toString), vm.options.fps.toString()) { v ->
                vm.updateOptions { it.copy(fps = v.toInt()) }
            }
            Dropdown("Swap every N frames", listOf("Auto", "1", "2", "3", "4", "6", "10", "15"), vm.options.swapEvery) { v ->
                vm.updateOptions { it.copy(swapEvery = v) }
            }
            Dropdown("Re-detect every N swaps", listOf("Auto", "1", "2", "3", "4", "8", "12", "16"), vm.options.detectEvery) { v ->
                vm.updateOptions { it.copy(detectEvery = v) }
            }
            Dropdown("Enhancement scope", listOf("Primary face only (faster)", "All faces"), vm.options.enhanceScope) { v ->
                vm.updateOptions { it.copy(enhanceScope = v) }
            }
            Dropdown("Primary face", listOf("Auto", "Slot 1", "Slot 2", "Slot 3", "Slot 4"), vm.options.primarySlot) { v ->
                vm.updateOptions { it.copy(primarySlot = v) }
            }
            Dropdown("Motion smoothing", listOf("Off", "Fast (blend)", "Quality (motion-compensated)"), vm.options.smoothMotion) { v ->
                vm.updateOptions { it.copy(smoothMotion = v) }
            }
            Dropdown("Compute", listOf("CPU only", "Auto / dedicated GPU"), vm.options.deviceMode) { v ->
                vm.updateOptions { it.copy(deviceMode = v) }
            }

            Text("Trim range", fontWeight = FontWeight.SemiBold, color = Slate, fontSize = 12.5.sp)
            Text("Start ${vm.options.trimStart}%", color = Muted, fontSize = 11.5.sp)
            Slider(
                value = vm.options.trimStart.toFloat(),
                onValueChange = { value -> vm.updateOptions { o -> o.copy(trimStart = value.toInt().coerceIn(0, 99)) } },
                valueRange = 0f..99f
            )
            Text("End ${vm.options.trimEnd}%", color = Muted, fontSize = 11.5.sp)
            Slider(
                value = vm.options.trimEnd.toFloat(),
                onValueChange = { value -> vm.updateOptions { o -> o.copy(trimEnd = value.toInt().coerceIn(1, 100)) } },
                valueRange = 1f..100f
            )

            OutlinedTextField(
                value = vm.options.password,
                onValueChange = { v -> vm.updateOptions { it.copy(password = v) } },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("Optional encrypted ZIP password") },
                singleLine = true,
                shape = RoundedCornerShape(12.dp)
            )
            Text(
                "With a password set, the Space returns an encrypted ZIP instead of a plain MP4. The password is never stored.",
                color = Muted,
                fontSize = 11.5.sp
            )
            GhostButton("Reset to recommended") { vm.resetOptions() }

            SubHeading("Save location")
            Row(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(11.dp))
                    .background(SoftBlue)
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    vm.outputFolderLabel(),
                    Modifier.weight(1f),
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                GhostButton("Choose folder…", Modifier.weight(1f)) { outputFolderPicker.launch(null) }
                if (vm.outputTreeUri != null) {
                    GhostButton("Use default", Modifier.weight(1f), danger = true) { vm.setOutputTree(null) }
                }
            }
            Text(
                "Finished videos and images save here instead of Movies/Phoenix and Pictures/Phoenix. " +
                    "If the chosen folder ever becomes unavailable, results fall back to the default " +
                    "location automatically rather than failing the job.",
                color = Muted,
                fontSize = 11.5.sp
            )
        }
    }
    }

    if (landscape) {
        Row(Modifier.fillMaxWidth().height(220.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(
                Modifier.weight(1.08f).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                TargetCard()
            }
            Column(
                Modifier.weight(0.92f).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                DetectCard()
                FacesCard()
                SkinCard()
                QualityCard()
            }
        }
    } else {
        TargetCard()
        DetectCard()
        FacesCard()
        SkinCard()
        QualityCard()
    }
}

@Composable
private fun ImageWorkspace(
    vm: PhoenixViewModel,
    picker: ActivityResultLauncher<Array<String>>,
    facePickers: List<ActivityResultLauncher<Array<String>>>
) {
    StepCard("01", "Target image", "The photo whose faces will be replaced.") {
        MediaDropZone(
            uri = vm.selectedImage,
            isVideo = false,
            emptyTitle = "Select an image",
            emptyHint = "JPG / PNG / WEBP / HEIC",
            onPick = { picker.launch(arrayOf("image/*")) },
            onClear = { vm.selectImage(null) }
        )
        ActionButton(
            text = if (vm.detectingImage) "Detecting\u2026" else "Detect faces",
            enabled = vm.selectedImage != null && !vm.detectingImage,
            busy = vm.detectingImage,
            onClick = { vm.detectImage() }
        )
        ErrorPanel(vm)
        DetectedFacesStrip(vm)
    }

    StepCard("02", "Replacement faces", "Tap a tile to upload a source face, or capture one that was detected.") {
        FaceSlotGrid(vm, facePickers)
    }

    StepCard("03", "Image output", "Quality preset and the last saved result.") {
        Dropdown("Quality", listOf("Fast", "Balanced", "Best", "Ultra"), vm.imageQuality) { vm.updateImageQuality(it) }
        val output = vm.imageResultUri
        if (output != null) PreviewPanel(output, "Saved to Pictures/Phoenix")
        else EmptyNote("No output yet \u2014 run a swap to produce one.")
    }
}

/* ----------------------------------------------------------------------- */
/* Media tiles                                                              */
/* ----------------------------------------------------------------------- */

@Composable
private fun MediaDropZone(
    uri: Uri?,
    isVideo: Boolean,
    framePercent: Int = 0,
    previewHeight: androidx.compose.ui.unit.Dp = 168.dp,
    emptyTitle: String,
    emptyHint: String,
    onPick: () -> Unit,
    onClear: () -> Unit
) {
    val thumb by rememberThumb(uri, isVideo, framePercent)

    if (uri == null) {
        val zone = RoundedCornerShape(18.dp)
        Column(
            Modifier
                .fillMaxWidth()
                .background(BurgundySoft, zone)
                .drawBehind {
                    drawRoundRect(
                        color = BurgundyLine,
                        cornerRadius = CornerRadius(18.dp.toPx(), 18.dp.toPx()),
                        style = Stroke(width = 1.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(14f, 10f), 0f))
                    )
                }
                .clip(zone)
                .clickable { onPick() }
                .padding(vertical = 18.dp, horizontal = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Box(Modifier.size(54.dp).clip(CircleShape).background(Color.White), contentAlignment = Alignment.Center) {
                Text(if (isVideo) "\uD83C\uDFAC" else "\uD83D\uDDBC", fontSize = 26.sp)
            }
            Text(emptyTitle, fontWeight = FontWeight.Bold, color = Slate, fontSize = 15.sp)
            Text(emptyHint, color = Muted, fontSize = 12.sp, textAlign = TextAlign.Center)
        }
        return
    }

    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .background(Mist)
            .border(1.dp, Line, RoundedCornerShape(18.dp))
            .padding(10.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier
                    .weight(1.15f)
                    .height(previewHeight)
                    .clip(RoundedCornerShape(14.dp))
                    .background(Slate),
                contentAlignment = Alignment.Center
            ) {
                val bmp = thumb.bitmap
                when {
                    bmp != null -> Image(
                        bitmap = bmp,
                        contentDescription = emptyTitle,
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit
                    )
                    thumb.loading -> CircularProgressIndicator(color = Gold, strokeWidth = 2.dp)
                    else -> Text(if (isVideo) "\uD83C\uDFAC" else "\uD83D\uDDBC", fontSize = 22.sp)
                }
                if (isVideo && thumb.hasImage) {
                    Text(
                        "FRAME ${framePercent}%",
                        color = Color.White,
                        fontSize = 8.sp,
                        fontWeight = FontWeight.Black,
                        modifier = Modifier
                            .align(Alignment.BottomStart)
                            .padding(4.dp)
                            .clip(RoundedCornerShape(5.dp))
                            .background(Color(0xCC071A35))
                            .padding(horizontal = 5.dp, vertical = 2.dp)
                    )
                }
            }
            Column(
                Modifier.weight(0.85f).padding(start = 8.dp),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Text(
                    thumb.displayName ?: uri.lastPathSegment ?: "Selected file",
                    fontWeight = FontWeight.Bold,
                    color = Ink,
                    fontSize = 12.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
                listOfNotNull(thumb.durationLabel(), thumb.dimensionLabel(), thumb.sizeLabel()).forEach { chip ->
                    Text(chip, color = Muted, fontSize = 10.sp, fontWeight = FontWeight.Bold, maxLines = 1)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        "Replace",
                        color = Slate,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.clickable { onPick() }.padding(vertical = 2.dp)
                    )
                    Text(
                        "Clear",
                        color = Burgundy,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.clickable { onClear() }.padding(vertical = 2.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun MetaChips(thumb: ThumbState) {
    val chips = listOfNotNull(thumb.durationLabel(), thumb.dimensionLabel(), thumb.sizeLabel())
    if (chips.isEmpty()) return
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        chips.forEach { chip ->
            Box(
                Modifier
                    .clip(RoundedCornerShape(7.dp))
                    .background(SoftGold)
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            ) {
                Text(chip, color = Color(0xFF7A6412), fontSize = 10.5.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun FaceSlotGrid(
    vm: PhoenixViewModel,
    pickers: List<ActivityResultLauncher<Array<String>>>
) {
    val faces = listOf(vm.face1, vm.face2, vm.face3, vm.face4)
    var more by remember { mutableStateOf(faces[2] != null || faces[3] != null) }
    var manage by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { vm.refreshSavedFaces() }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (index in 0..1) {
                Column(Modifier.weight(1f)) {
                    FaceSlotTile(
                        slot = index + 1,
                        uri = faces[index],
                        modifier = Modifier.fillMaxWidth(),
                        onPick = { pickers[index].launch(arrayOf("image/*")) },
                        onClear = { vm.clearFace(index + 1) },
                        sex = vm.slotSex.getOrNull(index),
                        onSex = { vm.cycleSlotSex(index + 1) }
                    )
                    SavedFaceBar(vm, index + 1, onManage = { manage = true })
                }
            }
        }
        Text(
            if (more) "Hide extra faces" else "More replacement faces",
            color = Color(0xFF0F766E),
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .clickable { more = !more }
                .padding(vertical = 2.dp)
        )
        if (more) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (index in 2..3) {
                    Column(Modifier.weight(1f)) {
                        FaceSlotTile(
                            slot = index + 1,
                            uri = faces[index],
                            modifier = Modifier.fillMaxWidth(),
                            onPick = { pickers[index].launch(arrayOf("image/*")) },
                            onClear = { vm.clearFace(index + 1) },
                            sex = vm.slotSex.getOrNull(index),
                            onSex = { vm.cycleSlotSex(index + 1) }
                        )
                        SavedFaceBar(vm, index + 1, onManage = { manage = true })
                    }
                }
            }
        }
    }
    if (manage) ManageFacesDialog(vm, onClose = { manage = false })
}

/**
 * Under each face slot (1.2.23): a drop-down of the saved faces (name + mini thumbnail) that puts the chosen
 * face in this slot, and - when the slot holds a picture that is not saved yet - "Save" to keep it under a name.
 */
@Composable
private fun SavedFaceBar(vm: PhoenixViewModel, slot: Int, onManage: () -> Unit) {
    var open by remember { mutableStateOf(false) }
    var naming by remember { mutableStateOf(false) }
    val uri = vm.faceInSlot(slot)
    val saved = vm.savedFaceFor(uri)
    Row(
        Modifier.fillMaxWidth().padding(top = 3.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box {
            Text(
                "\u25BE Saved (${vm.savedFaces.size})",
                color = Color(0xFF0F766E),
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color(0xFFE6F4F1))
                    .clickable { vm.refreshSavedFaces(); open = true }
                    .padding(horizontal = 6.dp, vertical = 3.dp)
            )
            DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
                if (vm.savedFaces.isEmpty()) {
                    DropdownMenuItem(
                        text = { Text("No saved faces yet. Pick a picture, then tap \u2606 Save.", fontSize = 12.sp) },
                        onClick = { open = false },
                        enabled = false
                    )
                }
                vm.savedFaces.forEach { f ->
                    DropdownMenuItem(
                        text = { Text(f.name, fontSize = 13.sp, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                        leadingIcon = { SavedFaceThumb(f, 34.dp) },
                        onClick = { open = false; vm.useSavedFace(slot, f) }
                    )
                }
                if (vm.savedFaces.isNotEmpty()) {
                    DropdownMenuItem(
                        text = { Text("Rename or delete saved faces\u2026", fontSize = 12.sp, color = Burgundy) },
                        onClick = { open = false; onManage() }
                    )
                }
            }
        }
        if (saved != null) {
            Text(
                saved.name,
                color = Ink,
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
        } else if (uri != null) {
            Text(
                "\u2606 Save",
                color = Burgundy,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable { naming = true }
                    .padding(horizontal = 4.dp, vertical = 3.dp)
            )
        }
    }
    if (naming) {
        FaceNameDialog(
            title = "Save face #$slot",
            initial = "",
            onDone = { name -> naming = false; vm.saveFaceFromSlot(slot, name) },
            onCancel = { naming = false }
        )
    }
}

@Composable
private fun SavedFaceThumb(face: SavedFace, size: androidx.compose.ui.unit.Dp) {
    val t by rememberThumb(Uri.fromFile(face.thumb), isVideo = false, maxPx = 160)
    Box(
        Modifier.size(size).clip(RoundedCornerShape(6.dp)).background(Color(0xFFEBF1F8)),
        contentAlignment = Alignment.Center
    ) {
        val b = t.bitmap
        if (b != null) {
            Image(bitmap = b, contentDescription = face.name, modifier = Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
        }
    }
}

@Composable
private fun FaceNameDialog(title: String, initial: String, onDone: (String) -> Unit, onCancel: () -> Unit) {
    var text by remember { mutableStateOf(initial) }
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text(title) },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it.take(40) },
                singleLine = true,
                label = { Text("Name") }
            )
        },
        confirmButton = { TextButton(onClick = { onDone(text.trim()) }, enabled = text.isNotBlank()) { Text("Save") } },
        dismissButton = { TextButton(onClick = onCancel) { Text("Cancel") } }
    )
}

@Composable
private fun ManageFacesDialog(vm: PhoenixViewModel, onClose: () -> Unit) {
    var renaming by remember { mutableStateOf<SavedFace?>(null) }
    var confirmDelete by remember { mutableStateOf<String?>(null) }
    AlertDialog(
        onDismissRequest = onClose,
        title = { Text("Saved faces") },
        text = {
            Column(
                Modifier.heightIn(max = 380.dp).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (vm.savedFaces.isEmpty()) Text("No saved faces.")
                vm.savedFaces.forEach { f ->
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        SavedFaceThumb(f, 40.dp)
                        Text(f.name, modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Text(
                            "Rename",
                            color = Color(0xFF0F766E),
                            fontWeight = FontWeight.Bold,
                            fontSize = 12.sp,
                            modifier = Modifier.clickable { renaming = f }.padding(4.dp)
                        )
                        Text(
                            if (confirmDelete == f.id) "Sure?" else "Delete",
                            color = Burgundy,
                            fontWeight = FontWeight.Bold,
                            fontSize = 12.sp,
                            modifier = Modifier
                                .clickable {
                                    if (confirmDelete == f.id) { confirmDelete = null; vm.deleteSavedFace(f.id) } else confirmDelete = f.id
                                }
                                .padding(4.dp)
                        )
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onClose) { Text("Done") } }
    )
    renaming?.let { f ->
        FaceNameDialog(
            title = "Rename face",
            initial = f.name,
            onDone = { n -> renaming = null; vm.renameSavedFace(f.id, n) },
            onCancel = { renaming = null }
        )
    }
}

@Composable
private fun FaceSlotTile(
    slot: Int,
    uri: Uri?,
    modifier: Modifier = Modifier,
    onPick: () -> Unit,
    onClear: () -> Unit,
    sex: Int? = null,
    onSex: () -> Unit = {}
) {
    val thumb by rememberThumb(uri, isVideo = false, maxPx = 320)
    val filled = uri != null

    val accent = if (slot % 2 == 0) Burgundy else Teal
    Column(
        modifier
            .shadow(4.dp, RoundedCornerShape(14.dp), ambientColor = Lift, spotColor = Lift)
            .clip(RoundedCornerShape(14.dp))
            .background(if (filled) Color.White else Mist)
            .border(1.dp, if (filled) accent else accent.copy(alpha = 0.35f), RoundedCornerShape(14.dp))
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(56.dp)
                .background(if (filled) Slate else Color(0xFFEBF1F8))
                .clickable { onPick() },
            contentAlignment = Alignment.Center
        ) {
            val bmp = thumb.bitmap
            when {
                bmp != null -> Image(
                    bitmap = bmp,
                    contentDescription = "Face $slot",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop
                )
                thumb.loading -> CircularProgressIndicator(
                    color = Gold,
                    strokeWidth = 2.dp,
                    modifier = Modifier.size(22.dp)
                )
                filled -> Text("\u26A0", fontSize = 20.sp)
                else -> Text("+", color = Color(0xFF0F766E), fontSize = 22.sp, fontWeight = FontWeight.Black)
            }

            Box(
                Modifier
                    .align(Alignment.TopStart)
                    .padding(6.dp)
                    .clip(CircleShape)
                    .background(if (filled) Burgundy else Color(0xFFCBD8E6))
                    .padding(horizontal = 7.dp, vertical = 2.dp)
            ) {
                Text(
                    "#$slot",
                    color = if (filled) Color.White else Slate,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Black
                )
            }
            // 1.2.65: who this slot's face goes on - the woman (F) or the man (M) in the video; ? = the Space decides. Tap to change.
            if (filled) {
                Box(Modifier.align(Alignment.TopEnd).padding(4.dp)) { SexTag(sex, onSex) }
            }
        }

        if (filled) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 6.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    thumb.displayName ?: "Face",
                    color = Ink,
                    fontSize = 9.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    "\u2715",
                    color = Burgundy,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Black,
                    modifier = Modifier.clickable { onClear() }.padding(horizontal = 4.dp)
                )
            }
        }
    }
}

@Composable
private fun DetectedFacesStrip(vm: PhoenixViewModel) {
    val detected = vm.detectedFaces
    val found = detected.count { it != null }
    var selected by remember { mutableStateOf<Int?>(null) }

    // Clear a stale selection if re-detection emptied that position.
    if (selected != null && detected.getOrNull(selected!!) == null) selected = null

    // These four tiles are always on screen, so it is obvious WHERE detected
    // faces land even before detection has been run (or when it fails).
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        if (found > 0) {
            Text("$found found", color = Color(0xFF0F766E), fontSize = 10.sp, fontWeight = FontWeight.Bold)
        }
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            (0..3).forEach { index ->
                DetectedFaceChip(
                    uri = detected.getOrNull(index),
                    index = index,
                    sex = vm.detectedSex.getOrNull(index),
                    selected = selected == index,
                    modifier = Modifier.weight(1f),
                    onFlip = { vm.flipDetectedSex(index) }
                ) { selected = if (selected == index) null else index }
            }
        }

        // Destination picker — only shown once a detected face is selected, so
        // the strip stays uncluttered until there is actually a choice to make.
        if (selected != null) {
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                (1..4).forEach { slot ->
                    Box(
                        Modifier
                            .weight(1f)
                            .height(38.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Burgundy)
                            .clickable {
                                vm.captureDetectedFaceTo(selected!!, slot)
                                selected = null
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            "\u2192 slot $slot",
                            color = Color.White,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun DetectedFaceChip(
    uri: Uri?,
    index: Int,
    sex: Int?,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onFlip: () -> Unit = {},
    onSelect: () -> Unit
) {
    val thumb by rememberThumb(uri, isVideo = false, maxPx = 240)
    val filled = uri != null

    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(72.dp)
                .clip(RoundedCornerShape(11.dp))
                .background(if (filled) Slate else Color(0xFFF0F4F9))
                .border(
                    if (selected) 2.dp else 1.dp,
                    when {
                        selected -> Gold
                        filled -> Burgundy.copy(alpha = 0.45f)
                        else -> Line
                    },
                    RoundedCornerShape(11.dp)
                )
                .clickable(enabled = filled) { onSelect() },
            contentAlignment = Alignment.Center
        ) {
            val bmp = thumb.bitmap
            when {
                bmp != null -> Image(
                    bitmap = bmp,
                    contentDescription = "Detected face ${index + 1}",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop
                )
                thumb.loading -> CircularProgressIndicator(
                    color = Gold,
                    strokeWidth = 2.dp,
                    modifier = Modifier.size(18.dp)
                )
                else -> Text("\uD83D\uDC64", fontSize = 19.sp, color = Muted)
            }
        }
        Text(
            when {
                selected -> "selected"
                filled -> "face #${index + 1}"
                else -> "empty"
            },
            color = if (selected) Gold else if (filled) Burgundy else Muted,
            fontSize = 9.5.sp,
            fontWeight = if (filled || selected) FontWeight.Bold else FontWeight.Normal
        )
        // 1.2.65: always shown on a found face - "?" when the Space sent no reading - and tapped to correct it
        if (filled) SexTag(sex, onFlip)
    }
}

/** 1.2.65: the woman / man tag: F (pink), M (blue), ? (grey, not known). Tapping it calls [onTap]. */
@Composable
private fun SexTag(sex: Int?, onTap: () -> Unit) {
    val (label, bg, fg) = when (sex) {
        0 -> Triple("F", Color(0xFFFCE7F3), Color(0xFF9D174D))
        1 -> Triple("M", Color(0xFFDBEAFE), Color(0xFF1D4ED8))
        else -> Triple("?", Color(0xFFE5E7EB), Color(0xFF4B5563))
    }
    Box(
        Modifier
            .clip(RoundedCornerShape(8.dp))
            .background(bg)
            .clickable { onTap() }
            .padding(horizontal = 10.dp, vertical = 2.dp)
    ) {
        Text(label, color = fg, fontSize = 12.sp, fontWeight = FontWeight.Black)
    }
}

@Composable
private fun ErrorPanel(vm: PhoenixViewModel) {
    val error = vm.lastError ?: return
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(13.dp))
            .background(SoftRed)
            .border(1.dp, Color(0xFFF1B8BE), RoundedCornerShape(13.dp))
            .padding(13.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("\u26A0  Last error", color = Burgundy, fontWeight = FontWeight.Black, fontSize = 11.sp, modifier = Modifier.weight(1f))
            Text(
                "\u2715",
                color = Muted,
                fontSize = 13.sp,
                modifier = Modifier.clip(CircleShape).clickable { vm.clearError() }.padding(4.dp)
            )
        }
        Text(error, color = Ink, fontSize = 11.5.sp)

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            GhostButton(
                if (vm.diagnosing) "Checking\u2026" else "Diagnose Space",
                Modifier.weight(1f)
            ) { vm.diagnoseSpace() }
        }

        if (vm.spaceEndpoints.isNotEmpty()) {
            Text(
                "Routes published by ${vm.spaceLabel}:",
                color = Slate,
                fontWeight = FontWeight.SemiBold,
                fontSize = 11.sp
            )
            vm.requiredEndpoints.forEach { route ->
                val present = vm.spaceEndpoints.contains(route)
                val spaceSig = vm.spaceSignatures[route]
                val clientSig = vm.clientSignatures[route]
                Column(Modifier.padding(bottom = 5.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            if (present) "\u2713" else "\u2715",
                            color = if (present) Color(0xFF15803D) else Burgundy,
                            fontWeight = FontWeight.Black,
                            fontSize = 11.sp
                        )
                        Spacer(Modifier.width(7.dp))
                        Text(
                            route,
                            color = if (present) Slate else Burgundy,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                    if (present && spaceSig != null) {
                        Text(
                            "Space expects: $spaceSig",
                            color = Muted,
                            fontSize = 10.sp,
                            modifier = Modifier.padding(start = 18.dp)
                        )
                        if (clientSig != null) {
                            Text(
                                "App sends: $clientSig",
                                color = Muted,
                                fontSize = 10.sp,
                                modifier = Modifier.padding(start = 18.dp)
                            )
                        }
                    }
                }
            }
            val extras = vm.spaceEndpoints.filterNot { vm.requiredEndpoints.contains(it) }
            if (extras.isNotEmpty()) {
                Text(
                    "Also available: ${extras.joinToString(", ")}",
                    color = Muted,
                    fontSize = 10.5.sp
                )
            }
            if (vm.missingEndpoints.isNotEmpty()) {
                Text(
                    "The missing routes must be added to the Space's Gradio app with a matching api_name= before this feature can work.",
                    color = Burgundy,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium
                )
            }
        }
    }
}

@Composable
private fun PreviewPanel(uri: Uri, caption: String) {
    val thumb by rememberThumb(uri, isVideo = false, maxPx = 800)
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(180.dp)
                .clip(RoundedCornerShape(13.dp))
                .background(Slate),
            contentAlignment = Alignment.Center
        ) {
            val bmp = thumb.bitmap
            when {
                bmp != null -> Image(
                    bitmap = bmp,
                    contentDescription = caption,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit
                )
                thumb.loading -> CircularProgressIndicator(color = Gold, strokeWidth = 2.dp)
                else -> Text(
                    thumb.error ?: "Preview unavailable",
                    color = Color(0xFFB9C7D8),
                    fontSize = 11.5.sp
                )
            }
        }
        Text(caption, color = Muted, fontSize = 11.sp)
    }
}

/* ----------------------------------------------------------------------- */
/* History                                                                  */
/* ----------------------------------------------------------------------- */

@Composable
private fun HistoryVideoThumb(uriString: String) {
    // Do not decode History videos with MediaMetadataRetriever. After a few
    // saved jobs that native decoder OOMs / SIGSEGVs and Android shows
    // "keeps stopping". A placeholder is enough; Download still works.
    Box(
        Modifier
            .fillMaxWidth()
            .height(72.dp)
            .clip(RoundedCornerShape(11.dp))
            .background(BurgundySoft)
            .border(1.dp, BurgundyLine, RoundedCornerShape(11.dp)),
        contentAlignment = Alignment.Center
    ) {
        Text("Video ready · tap Download", color = Burgundy, fontSize = 12.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun HistoryWorkspace(vm: PhoenixViewModel) {
    StepCard("\u2261", "History", "Every Phoenix job is tracked, including jobs running on multiple Spaces at once.") {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            GhostButton("Refresh", Modifier.weight(1f)) { vm.refreshHistory() }
            GhostButton("Merge parts", Modifier.weight(1f)) { vm.mergeSplitGroup() }
            GhostButton("Clear all", Modifier.weight(1f), danger = true) { vm.clearHistory() }
        }
        if (vm.activeJobCount > 0) {
            Text(
                "${vm.activeJobCount}/${PhoenixViewModel.MAX_SPACES} Phoenix jobs currently monitored",
                color = Burgundy,
                fontWeight = FontWeight.Bold,
                fontSize = 12.sp
            )
        }
        if (vm.history.isEmpty()) EmptyNote("No Phoenix jobs yet.")

        vm.history.forEach { item ->
            val done = item.status == "Done"
            val failed = item.status == "Failed"
            val onServer = item.status in setOf("Waiting for network", "Ready on server", "On server", "Reconnecting")
            Card(
                shape = RoundedCornerShape(14.dp),
                colors = CardDefaults.cardColors(
                    containerColor = when {
                        failed -> SoftRed
                        onServer -> SoftGold
                        done -> Color.White
                        else -> SoftBlue
                    }
                ),
                border = BorderStroke(1.dp, Line)
            ) {
                Column(
                    Modifier.fillMaxWidth().padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    if (done && !item.uri.isNullOrBlank()) {
                        HistoryVideoThumb(item.uri)
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(
                                item.name,
                                fontWeight = FontWeight.Bold,
                                fontSize = 13.sp,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                "${item.kind} \u00B7 ${item.spaceLabel}",
                                color = Muted,
                                fontSize = 11.sp
                            )
                        }
                        Box(
                            Modifier
                                .clip(RoundedCornerShape(7.dp))
                                .background(
                                    when {
                                        failed -> Color(0xFFF8D7DB)
                                        onServer -> Color(0xFFFBE7C0)
                                        done -> Color(0xFFDCF3E4)
                                        else -> Color(0xFFD9E8F7)
                                    }
                                )
                                .padding(horizontal = 8.dp, vertical = 4.dp)
                        ) {
                            Text(
                                item.status.uppercase(),
                                color = if (failed) Burgundy else Slate,
                                fontSize = 9.5.sp,
                                fontWeight = FontWeight.Black
                            )
                        }
                    }

                    // 1.2.74: why a part failed (it was only in the card's name, cut off after "part...")
                    if (failed) {
                        val why = item.detail.ifBlank { item.eta }.takeIf { it.isNotBlank() && it != "\u2014" && it != "-" }
                        if (why != null) Text(why, color = Burgundy, fontSize = 11.sp, maxLines = 6)
                    }
                    if (item.status !in setOf("Done", "Failed", "Monitoring stopped")) {
                        LinearProgressIndicator(
                            progress = { item.progress.coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                            color = Burgundy,
                            trackColor = Color(0xFFDFE8F2)
                        )
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("${(item.progress * 100).toInt()}%", color = Muted, fontSize = 10.5.sp)
                            Text(item.eta, color = Muted, fontSize = 10.5.sp)
                        }
                    }

                    Row(
                        Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT)
                                .format(Date(item.createdAt)),
                            color = Muted,
                            fontSize = 10.5.sp
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            // 1.2.64: a Lost job is gone from its Space - Resume cannot bring it back
                            val showResume = !item.remoteJobId.isNullOrBlank() && !done && item.uri.isNullOrBlank() &&
                                item.status !in setOf("Replaced", "Lost", "Missing")
                            val showRedo = item.partCount > 1 && !item.groupId.isNullOrBlank() && item.status !in setOf("Done", "Replaced")
                            // 1.2.64: a Lost or Missing card can be removed (it had only Redo part)
                            val showDelete = item.status in setOf("Lost", "Missing")
                            when {
                                showResume || showRedo -> {
                                    if (item.status == "Missing" && !item.remoteJobId.isNullOrBlank()) {      // 1.2.78: before rendering it again
                                        TextButton({ vm.fetchFileAgain(item.id, askAnyway = true) }) {
                                            Text("Get video again", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                                        }
                                    }
                                    if (showResume) {
                                        TextButton({ vm.retryJob(item.id) }) {
                                            Text("Resume", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                                        }
                                    }
                                    if (showRedo) {
                                        TextButton({ vm.redoSplitPart(item.id) }) {
                                            Text("Redo part", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                                        }
                                    }
                                    if (showDelete) {
                                        TextButton({ vm.removeHistory(item.id) }) {
                                            Text("Delete", color = Muted, fontSize = 12.sp)
                                        }
                                    }
                                }
                                item.status !in setOf("Done", "Failed", "Monitoring stopped", "Replaced") && item.remoteJobId != null ->
                                    TextButton({ vm.cancelJob(item.id) }) {
                                        Text("Stop", color = Burgundy, fontSize = 12.sp)
                                    }
                                done && !item.uri.isNullOrBlank() -> {
                                    TextButton({ vm.downloadToDownloads(item) }) {
                                        Text("Download", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                                    }
                                    TextButton({ vm.removeHistory(item.id) }) {
                                        Text("Delete", color = Muted, fontSize = 12.sp)
                                    }
                                }
                                done && item.uri.isNullOrBlank() && !item.remoteJobId.isNullOrBlank() && item.kind == "Video" -> {
                                    // 1.2.75: finished, but no video file on this phone (the merge cannot use it): fetch it from the Space again
                                    TextButton({ vm.getVideoAgain(item.id) }) {
                                        Text("Get video again", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.sp)
                                    }
                                    TextButton({ vm.removeHistory(item.id) }) {
                                        Text("Delete", color = Muted, fontSize = 12.sp)
                                    }
                                }
                                else ->
                                    TextButton({ vm.removeHistory(item.id) }) {
                                        Text("Delete", color = Muted, fontSize = 12.sp)
                                    }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* ----------------------------------------------------------------------- */
/* Always-visible processing Space selector                                 */
/* ----------------------------------------------------------------------- */

@Composable
private fun TopSpaceSelectorBar(vm: PhoenixViewModel) {
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    Surface(modifier = Modifier.fillMaxWidth(), color = Page) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 2.dp)) {
            // In landscape the pinned header competes directly with the work
            // area, so collapse to a single row: label + chips inline. The
            // "PROCESSING SPACE" caption and "Choose before Start" hint are
            // both dropped - they are guidance, not state.
            if (isLandscape) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    val current = vm.spaces.getOrNull(vm.selectedSpaceIndex)
                    Text(
                        current?.label?.ifBlank { "Space ${vm.selectedSpaceIndex + 1}" } ?: "Space ${vm.selectedSpaceIndex + 1}",
                        color = Ink, fontSize = 12.sp, fontWeight = FontWeight.Bold,
                        maxLines = 1, overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.widthIn(max = 120.dp)
                    )
                    Spacer(Modifier.width(10.dp))
                    SpaceChipRow(vm)
                }
            } else {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("PROCESSING SPACE", color = Burgundy, fontSize = 9.5.sp, fontWeight = FontWeight.Black, letterSpacing = 1.sp)
                        val current = vm.spaces.getOrNull(vm.selectedSpaceIndex)
                        Text(current?.label?.ifBlank { "Space ${vm.selectedSpaceIndex + 1}" } ?: "Space ${vm.selectedSpaceIndex + 1}", color = Ink, fontSize = 14.sp, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                    Text("Choose before Start", color = Muted, fontSize = 9.5.sp, fontWeight = FontWeight.SemiBold)
                }
                Spacer(Modifier.height(6.dp))
                SpaceChipRow(vm)
            }
        }
    }
}

/* ----------------------------------------------------------------------- */
/* Connection (up to MAX_SPACES Spaces)                                     */
/* ----------------------------------------------------------------------- */

@Composable
private fun ConnectionCard(
    vm: PhoenixViewModel,
    open: Boolean,
    toggle: () -> Unit,
    token: String,
    setToken: (String) -> Unit,
    clearToken: () -> Unit,
    onPickPack: () -> Unit
) {
    StepCard(
        "\u2699",
        "Connection",
        "Up to ${PhoenixViewModel.MAX_SPACES} independent Hugging Face Spaces. Tap a number to route the next job to it \u2014 running jobs continue in parallel."
    ) {
        val current = vm.spaces.getOrNull(vm.selectedSpaceIndex)
        Row(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(11.dp))
                .background(SoftBlue)
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    current?.label?.ifBlank { "Unnamed Space" } ?: "Space ${vm.selectedSpaceIndex + 1}",
                    fontWeight = FontWeight.Bold, fontSize = 13.sp
                )
                Text(
                    current?.url?.removePrefix("https://")?.ifBlank { "Not configured" } ?: "Not configured",
                    color = Muted, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis
                )
                if (current != null && current.url.isNotBlank()) {          // 1.2.62: its status on Hugging Face
                    val st = vm.spaceStage(current.url)
                    val bz = vm.isSpaceBusy(current.url)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(7.dp).clip(CircleShape).background(spaceStatusColor(st, bz)))
                        Spacer(Modifier.width(5.dp))
                        Text(vm.spaceStageText(st) + if (bz) " \u00B7 job running" else "",
                            color = Slate, fontSize = 10.5.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
            Text("Targeted next", color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 10.sp)
        }

        Row(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .background(if (vm.hfTokenSet) Color(0xFFE9F7EE) else SoftGold)
                .padding(horizontal = 11.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(if (vm.hfTokenSet) "\uD83D\uDD12" else "\u26A0", fontSize = 13.sp)
            Spacer(Modifier.width(8.dp))
            Text(
                if (vm.hfTokenSet) "Token stored in Android Keystore"
                else "No token saved \u2014 private Spaces will reject requests",
                color = Slate,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium
            )
        }

        // 1.2.62: pause / restart each Space from the app
        var ctlOpen by remember { mutableStateOf(false) }
        DisclosureRow(
            label = if (ctlOpen) "Hide pause / restart" else "Pause / restart Spaces",
            open = ctlOpen,
            onClick = {
                ctlOpen = !ctlOpen
                if (ctlOpen && vm.spaceStages.isEmpty() && vm.hfTokenSet) vm.refreshSpaceStages()
            }
        )
        if (ctlOpen) SpaceControlPanel(vm)
        vm.spaceConfirm?.let { SpaceConfirmDialog(vm, it) }

        DisclosureRow(
            label = if (open) "Hide connection settings" else "Edit Space settings & token",
            open = open,
            onClick = toggle
        )

        if (open) {
            vm.spaces.forEachIndexed { index, space ->
                SubHeading("Space ${index + 1}")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedTextField(
                        value = space.label,
                        onValueChange = { vm.updateSpaceLabel(index, it) },
                        modifier = Modifier.weight(1f),
                        label = { Text("Name") },
                        singleLine = true,
                        shape = RoundedCornerShape(12.dp)
                    )
                }
                OutlinedTextField(
                    value = space.url,
                    onValueChange = { vm.updateSpaceUrl(index, it) },
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("Space ${index + 1} URL") },
                    placeholder = { Text("https://your-space.hf.space") },
                    singleLine = true,
                    shape = RoundedCornerShape(12.dp)
                )
            }

            SubHeading("Shared API settings")
            OutlinedTextField(
                value = vm.endpoint,
                onValueChange = { vm.endpoint = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("Submit endpoint") },
                singleLine = true,
                shape = RoundedCornerShape(12.dp)
            )
            OutlinedTextField(
                value = token,
                onValueChange = setToken,
                modifier = Modifier.fillMaxWidth(),
                label = { Text("Hugging Face token") },
                placeholder = { Text("Paste, then Save") },
                singleLine = true,
                shape = RoundedCornerShape(12.dp)
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                ActionButton("Save token", Modifier.weight(1f)) { vm.saveToken(token); clearToken() }
                GhostButton("Test Space", Modifier.weight(1f)) { vm.discoverSpace() }
            }
            GhostButton(if (vm.diagnosing) "Checking routes\u2026" else "Diagnose API routes") { vm.diagnoseSpace() }
            if (vm.hfTokenSet) {
                GhostButton("Remove stored token", danger = true) { vm.saveToken(""); clearToken() }
            }
            SubHeading("Update every Space")
            Text(
                "Pick the unzipped pack files, then push. The saved token must be allowed to write. A Space that is rendering is updated when its job ends, so no running job is lost.",
                color = Muted,
                fontSize = 11.5.sp
            )
            GhostButton("Pick package files") { onPickPack() }
            if (vm.packFiles.isNotEmpty()) {
                Text("${vm.packFiles.size} files selected", color = Slate, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
            }
            ActionButton(
                text = if (vm.packPushing) "Updating Spaces\u2026" else "Push to all Spaces",
                enabled = !vm.packPushing && vm.packFiles.isNotEmpty(),
                busy = vm.packPushing,
                onClick = { vm.pushPackToAllSpaces() }
            )
            if (vm.packStatus.isNotBlank()) {
                Text(vm.packStatus, color = Slate, fontSize = 11.5.sp)
            }
            if (vm.pendingUpdates.isNotEmpty()) {
                Text(
                    "Waiting for their job to end: ${vm.pendingUpdates.joinToString(", ")}",
                    color = Slate, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold
                )
                GhostButton("Cancel waiting updates", danger = true) { vm.cancelPendingUpdates() }
            }
        }
    }
}

/** 1.2.62: the colour of a Space's status - green running, blue one of this phone's jobs on it, amber paused, red error,
 *  light blue starting / building, grey asleep or not read. */
private fun spaceStatusColor(stage: String?, busy: Boolean): Color = when {
    stage == "PAUSED" -> Color(0xFFD69E2E)
    stage != null && (stage.endsWith("ERROR") || stage == "NO_APP_FILE") -> Color(0xFFD92D20)
    busy -> Color(0xFF2886DE)
    stage == "RUNNING" -> Color(0xFF1E9E5A)
    stage in setOf("BUILDING", "RUNNING_BUILDING", "APP_STARTING", "RUNNING_APP_STARTING") -> Color(0xFF7CB9F0)
    else -> Color(0xFF94A3B8)
}

/** 1.2.62: one row per configured Space - its state on Hugging Face, Pause, and Restart (Resume when paused). */
@Composable
private fun SpaceControlPanel(vm: PhoenixViewModel) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
            "Pausing stops a Space until you resume it; paused time costs nothing. Restarting reloads it (a few minutes). " +
                "Both need the saved token to have write access. A paused Space gets no jobs and no split parts.",
            color = Muted, fontSize = 11.5.sp
        )
        if (!vm.hfTokenSet) {
            Text("Save a Hugging Face token with write access first (Edit Space settings & token).",
                color = Gold, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        }
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically) {
            listOf("Running" to spaceStatusColor("RUNNING", false), "Job running" to spaceStatusColor("RUNNING", true),
                "Paused" to spaceStatusColor("PAUSED", false), "Starting" to spaceStatusColor("BUILDING", false),
                "Error" to spaceStatusColor("RUNTIME_ERROR", false), "Asleep / not read" to spaceStatusColor(null, false)).forEach { (t, col) ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(col))
                    Spacer(Modifier.width(4.dp))
                    Text(t, color = Muted, fontSize = 10.5.sp)
                }
            }
        }
        GhostButton(if (vm.spaceStagesChecking) "Checking\u2026" else "Check status") { vm.refreshSpaceStages() }
        vm.spaces.forEachIndexed { index, space ->
            if (space.url.isBlank()) return@forEachIndexed
            val stage = vm.spaceStage(space.url)
            val acting = vm.spaceIsActing(space.url)
            val paused = stage == "PAUSED"
            val busy = vm.isSpaceBusy(space.url)
            val stageColor = when {
                stage == "RUNNING" -> GoodGreen
                paused -> Gold
                stage != null && (stage.endsWith("ERROR") || stage == "NO_APP_FILE") -> Color(0xFFB42318)
                else -> Muted
            }
            val err = vm.spaceError(space.url)
            Row(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.White)
                    .border(1.dp, Line, RoundedCornerShape(12.dp))
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(Modifier.size(9.dp).clip(CircleShape).background(spaceStatusColor(stage, busy)))
                Spacer(Modifier.width(8.dp))
                Column(Modifier.weight(1f)) {
                    Text("${index + 1} \u00B7 ${space.label.ifBlank { "Space ${index + 1}" }}",
                        color = Ink, fontWeight = FontWeight.Bold, fontSize = 12.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text(
                        (if (acting) "Working\u2026" else vm.spaceStageText(stage)) + if (busy) " \u00B7 job running" else "",
                        color = stageColor, fontSize = 11.sp, fontWeight = FontWeight.SemiBold
                    )
                    if (err != null) {
                        Text(err.take(160), color = Color(0xFFB42318), fontSize = 10.5.sp, maxLines = 3, overflow = TextOverflow.Ellipsis)
                    }
                }
                val canAct = vm.hfTokenSet && !acting
                Text(
                    "Pause",
                    color = if (canAct && !paused) Burgundy else Color(0xFF94A3B8),
                    fontWeight = FontWeight.Bold, fontSize = 12.5.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled = canAct && !paused) { vm.askSpaceAction(index, "pause") }
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                )
                Text(
                    if (paused) "Resume" else "Restart",
                    color = if (canAct) Burgundy else Color(0xFF94A3B8),
                    fontWeight = FontWeight.Bold, fontSize = 12.5.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled = canAct) { vm.askSpaceAction(index, "restart") }
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                )
            }
        }
        if (vm.spaceAdminMessage.isNotBlank()) {
            Text(vm.spaceAdminMessage, color = Slate, fontSize = 11.5.sp)
        }
    }
}

/** 1.2.62: asked before every pause or restart; says plainly when a job is running there (it would be lost). */
@Composable
private fun SpaceConfirmDialog(vm: PhoenixViewModel, c: PhoenixViewModel.SpaceConfirm) {
    val pausing = c.action == "pause"
    val verb = if (pausing) "Pause" else if (c.paused) "Resume" else "Restart"
    val doing = if (pausing) "Pausing" else if (c.paused) "Resuming" else "Restarting"
    AlertDialog(
        onDismissRequest = { vm.dismissSpaceAction() },
        title = { Text("$verb ${c.label}?") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    when {
                        pausing -> "It stops until you resume it, takes no jobs, and costs nothing while paused."
                        c.paused -> "It starts again; that takes a few minutes. Then it takes jobs again."
                        else -> "It stops and starts again; that takes a few minutes."
                    },
                    fontSize = 13.sp
                )
                when {
                    c.checking -> Text("Checking whether a job is running there\u2026", color = Muted, fontSize = 12.5.sp)
                    c.jobRunning -> Text(
                        "A job is running on this Space (or it did not answer). $doing it stops that job, and it cannot " +
                            "be resumed: the Space keeps nothing.",
                        color = Color(0xFFB42318), fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold
                    )
                    !c.paused -> Text("No job is running there.", color = GoodGreen, fontSize = 12.5.sp)
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { vm.confirmSpaceAction() }, enabled = !c.checking) {
                Text(if (c.jobRunning) "$verb anyway" else verb,
                    color = if (c.checking) Color(0xFF94A3B8) else if (c.jobRunning) Color(0xFFB42318) else Burgundy,
                    fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = { TextButton(onClick = { vm.dismissSpaceAction() }) { Text("Cancel") } }
    )
}

/**
 * Modern Space selector — compact numbered pills with live busy indicator.
 * Selected Space gets a filled primary treatment; busy Spaces show a green pulse.
 */
@Composable
private fun SpaceChipRow(vm: PhoenixViewModel, modifier: Modifier = Modifier) {
    Row(modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        vm.spaces.forEachIndexed { index, space ->
            val selected = vm.selectedSpaceIndex == index
            val configured = space.url.isNotBlank()
            val busy = vm.isSpaceBusy(space.url)
            val bg by animateColorAsState(if (selected) Burgundy else Color.White, animationSpec = tween(180), label = "spaceBg")
            val fg by animateColorAsState(if (selected) Color.White else Ink, animationSpec = tween(180), label = "spaceFg")
            val border = if (selected) Color.Transparent else if (configured) Line else Color(0xFFE8EDF3)
            val statusColor = if (!configured) Color(0xFFCBD5E1) else spaceStatusColor(vm.spaceStage(space.url), busy)   // 1.2.62
            // Compact pill. The old 72x72 tile repeated "SPACE n" AND the number
            // AND a status word - three ways of saying the same thing, costing
            // ~72dp of permanently-pinned height. The dot carries status, the
            // number carries identity; the selected Space's full name is shown
            // once in the header row above.
            Row(
                Modifier
                    .height(32.dp)
                    .widthIn(min = 36.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(bg)
                    .border(1.dp, border, RoundedCornerShape(12.dp))
                    .clickable { vm.selectProcessingSpace(index) }
                    .padding(horizontal = 8.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(Modifier.size(6.dp).clip(CircleShape).background(statusColor))
                Spacer(Modifier.width(6.dp))
                Text("${index + 1}", color = fg, fontSize = 13.sp, fontWeight = FontWeight.Black)
            }
        }
    }
}

@Composable
private fun PrivacyCard(onClick: () -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .background(Color.White)
            .border(1.dp, Line, RoundedCornerShape(18.dp))
            .clickable { onClick() }
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            Modifier
                .size(22.dp)
                .clip(RoundedCornerShape(7.dp))
                .background(SoftBlue),
            contentAlignment = Alignment.Center
        ) {
            Text("⛨", fontSize = 16.sp)
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text("Privacy", fontWeight = FontWeight.Bold, fontSize = 13.sp, color = Ink)
        }
        Text("›", color = Muted, fontSize = 22.sp, fontWeight = FontWeight.Light)
    }
}

/* ----------------------------------------------------------------------- */
/* Bottom action bar - the primary Swap command                             */
/* ----------------------------------------------------------------------- */

@Composable
private fun BottomActionBar(vm: PhoenixViewModel) {
    val blocked = vm.swapBlockReason
    val enabled = blocked == null
    val label = when {
        vm.activeJobCount > 0 && vm.activeTab != "Image" -> "Start another swap"
        vm.activeTab == "Image" -> "Swap faces"
        else -> "Start swap"
    }
    Surface(color = Color.White, shadowElevation = 10.dp, tonalElevation = 2.dp, shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 11.dp).navigationBarsPadding(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (vm.running || vm.progress > 0f) {
                LinearProgressIndicator(progress = { vm.progress.coerceIn(0f,1f) }, modifier = Modifier.fillMaxWidth().height(4.dp).clip(CircleShape), color = Burgundy, trackColor = Color(0xFFE9EDF3))
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(blocked ?: if (vm.activeJobCount > 0) "${vm.activeJobCount} job${if (vm.activeJobCount == 1) "" else "s"} running" else "Ready to process", color = if (enabled) Ink else Burgundy, fontSize = 11.5.sp, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text(if (enabled) "Using ${vm.spaceLabel}" else "Complete the required steps above", color = Muted, fontSize = 9.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Spacer(Modifier.width(12.dp))
                Box(
                    Modifier
                        .widthIn(min = 156.dp)
                        .height(50.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(if (enabled) Brush.horizontalGradient(listOf(BurgundyLite, Burgundy, Color(0xFF0F548C))) else Brush.horizontalGradient(listOf(Color(0xFFE4E9EF), Color(0xFFD5DCE5))))
                        .clickable(enabled = enabled) { vm.startProcessing() },
                    contentAlignment = Alignment.Center
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(if (vm.running) "Processing…" else "✦", color = if (enabled) Color.White else Color(0xFF94A3B8), fontWeight = FontWeight.Black, fontSize = if (vm.running) 14.sp else 18.sp)
                        Spacer(Modifier.width(7.dp))
                        Text(label, color = if (enabled) Color.White else Color(0xFF94A3B8), fontWeight = FontWeight.Black, fontSize = 13.sp)
                    }
                }
            }
        }
    }
}

/* ----------------------------------------------------------------------- */
/* Shared building blocks                                                   */
/* ----------------------------------------------------------------------- */

@Composable
private fun SpaceJobReadout(vm: PhoenixViewModel) {
    val url = vm.spaces.getOrNull(vm.selectedSpaceIndex)?.url.orEmpty()
    val item = vm.history.firstOrNull {
        it.spaceUrl == url && it.status !in setOf("Done", "Failed", "Monitoring stopped", "Replaced")
    }
    Column(horizontalAlignment = Alignment.End) {
        if (item != null) {
            val uploading = item.status.contains("upload", true) ||
                item.status in setOf("Connecting", "Submitting", "Starting", "Queued")
            val up = Regex("""(\d+)\s*%""").find(item.detail)?.groupValues?.getOrNull(1)
            Text(
                if (uploading) "Upload ${up ?: ((item.progress * 100).toInt())}%" else "Upload done",
                color = Color(0xFF0F766E),
                fontSize = 8.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1
            )
            if (!uploading) {
                Text(
                    "Processing ${(item.progress * 100).toInt()}% · ${item.status}",
                    color = Burgundy,
                    fontSize = 8.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Regex("""Frames\s+\d+/\d+""").find(item.detail)?.value?.let { frames ->
                Text(frames, color = Color(0xFF1D4ED8), fontSize = 8.sp, fontWeight = FontWeight.Bold, maxLines = 1)
            }
            val msg = item.detail.ifBlank { item.eta }.substringBefore(" · Frames")
            if (msg.isNotBlank()) {
                Text(
                    msg,
                    color = Muted,
                    fontSize = 8.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                    textAlign = TextAlign.End
                )
            }
        } else if (vm.status.isNotBlank()) {
            Text(
                vm.status,
                color = Muted,
                fontSize = 8.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                textAlign = TextAlign.End
            )
        }
    }
}

@Composable
private fun StepCard(
    badge: String,
    title: String,
    @Suppress("UNUSED_PARAMETER") subtitle: String,
    compact: Boolean = false,
    aside: (@Composable () -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit
) {
    val shape = RoundedCornerShape(if (compact) 16.dp else 20.dp)
    Card(
        modifier = Modifier.shadow(6.dp, shape, ambientColor = Lift, spotColor = Lift),
        shape = shape,
        colors = CardDefaults.cardColors(containerColor = Color.White),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
        border = BorderStroke(1.dp, Line)
    ) {
        Column(
            Modifier.fillMaxWidth().padding(if (compact) 10.dp else 14.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 12.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    Modifier
                        .size(if (compact) 26.dp else 30.dp)
                        .clip(CircleShape)
                        .background(Brush.linearGradient(listOf(Ember, Burgundy))),
                    contentAlignment = Alignment.Center
                ) {
                    Text(badge, color = Color.White, fontWeight = FontWeight.Black, fontSize = if (compact) 10.sp else 11.sp)
                }
                Spacer(Modifier.width(10.dp))
                Text(
                    title,
                    fontWeight = FontWeight.Bold,
                    fontSize = if (compact) 14.sp else 16.sp,
                    color = Ink,
                    maxLines = 1
                )
                if (aside != null) {
                    Spacer(Modifier.width(6.dp))
                    Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) { aside() }
                }
            }
            content()
        }
    }
}

@Composable
private fun SubHeading(text: String) {
    Text(
        text.uppercase(),
        color = Muted,
        fontWeight = FontWeight.Bold,
        fontSize = 11.sp,
        letterSpacing = 0.8.sp,
        modifier = Modifier.padding(top = 4.dp, bottom = 2.dp)
    )
}

@Composable
private fun EmptyNote(text: String) {
    Box(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(Mist)
            .border(1.dp, Line, RoundedCornerShape(16.dp))
            .padding(vertical = 22.dp, horizontal = 16.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(text, color = Muted, fontSize = 13.sp, textAlign = TextAlign.Center)
    }
}

@Composable
private fun DisclosureRow(label: String, open: Boolean, onClick: () -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(if (open) BurgundySoft else Mist)
            .border(1.dp, if (open) BurgundyLine else Line, RoundedCornerShape(14.dp))
            .clickable { onClick() }
            .padding(horizontal = 14.dp, vertical = 13.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label,
            color = if (open) Burgundy else Slate,
            fontWeight = FontWeight.SemiBold,
            fontSize = 13.sp,
            modifier = Modifier.weight(1f)
        )
        Text(
            if (open) "▴" else "▾",
            color = if (open) Burgundy else Muted,
            fontSize = 12.sp
        )
    }
}

@Composable
private fun PresetButtons(vm: PhoenixViewModel) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        listOf("Speed", "Optimized", "Balanced", "Mobile HQ", "Quality", "HQ").forEach { name ->
            Box(
                Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Mist)
                    .border(1.dp, Line, RoundedCornerShape(12.dp))
                    .clickable {
                        when (name) {
                            "Speed" -> vm.updateOptions { it.copy(resolution = "640p (Fast)", quality = "Balanced", swapEvery = "3", detectEvery = "3", detectInterval = 6) }
                            // "Auto" hands frame-skip to the quality tier. Pinning
                            // these to "1" (as they were) forced every-frame
                            // processing and made the tier choice meaningless.
                            "Optimized" -> vm.updateOptions { it.copy(resolution = "720p (HD)", quality = "Optimized", enhancer = "None", swapEvery = "Auto", detectEvery = "Auto", detectInterval = 4) }
                            "Balanced" -> vm.updateOptions { it.copy(resolution = "720p (HD)", quality = "Balanced", enhancer = "None", swapEvery = "Auto", detectEvery = "Auto", detectInterval = 4) }
                            "Mobile HQ" -> vm.updateOptions { it.copy(resolution = "680p", quality = "Ultra", swapEvery = "Auto", detectEvery = "Auto", detectInterval = 4) }
                            // Quality/HQ deliberately stay at 1/1 - these presets
                            // exist to trade speed for maximum stability.
                            "Quality" -> vm.updateOptions { it.copy(resolution = "720p (HD)", quality = "Best", enhancer = "None", swapEvery = "1", detectEvery = "1", detectInterval = 4) }
                            "HQ" -> vm.updateOptions { it.copy(resolution = "900p (HD+)", quality = "Ultra", swapEvery = "1", detectEvery = "1", detectInterval = 4) }
                        }
                    }
                    .padding(vertical = 11.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(name, color = Slate, fontSize = 10.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
            }
        }
    }
}

@Composable
private fun Dropdown(
    label: String,
    values: List<String>,
    selected: String,
    onSelect: (String) -> Unit
) {
    var open by remember { mutableStateOf(false) }
    Box {
        Row(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(Mist)
                .border(1.dp, Line, RoundedCornerShape(14.dp))
                .clickable { open = true }
                .padding(horizontal = 14.dp, vertical = 13.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(label, color = Slate, fontSize = 12.5.sp, modifier = Modifier.weight(1f))
            Text(selected, color = Burgundy, fontWeight = FontWeight.Bold, fontSize = 12.5.sp)
            Spacer(Modifier.width(6.dp))
            Text("\u25BE", color = Muted, fontSize = 11.sp)
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            values.forEach { v ->
                DropdownMenuItem(
                    text = { Text(v, fontSize = 13.sp) },
                    onClick = { onSelect(v); open = false }
                )
            }
        }
    }
}

@Composable
private fun ActionButton(
    text: String,
    modifier: Modifier = Modifier.fillMaxWidth(),
    enabled: Boolean = true,
    busy: Boolean = false,
    onClick: () -> Unit
) {
    val shape = RoundedCornerShape(16.dp)
    Row(
        modifier
            .height(50.dp)
            .shadow(if (enabled) 6.dp else 0.dp, shape, ambientColor = Burgundy.copy(alpha = 0.25f), spotColor = Burgundy.copy(alpha = 0.35f))
            .clip(shape)
            .background(
                if (enabled) Brush.horizontalGradient(listOf(BurgundyLite, Burgundy))
                else Brush.horizontalGradient(listOf(Color(0xFFE9EDF3), Color(0xFFE1E6EE)))
            )
            .clickable(enabled = enabled && !busy, role = androidx.compose.ui.semantics.Role.Button, onClick = onClick)
            .padding(horizontal = 16.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (busy) { CircularProgressIndicator(Modifier.size(16.dp), color = Color.White, strokeWidth = 2.dp); Spacer(Modifier.width(9.dp)) }
        Text(text, color = if (enabled) Color.White else Color(0xFF94A3B8), fontWeight = FontWeight.Black, fontSize = 14.sp)
    }
}

@Composable
private fun GhostButton(
    text: String,
    modifier: Modifier = Modifier.fillMaxWidth(),
    danger: Boolean = false,
    onClick: () -> Unit
) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.height(46.dp),
        shape = RoundedCornerShape(14.dp),
        border = BorderStroke(1.dp, if (danger) Burgundy.copy(alpha = .35f) else Color(0xFFD9DFEA)),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = if (danger) Burgundy else Slate)
    ) { Text(text, fontWeight = FontWeight.Bold, fontSize = 13.sp) }
}
