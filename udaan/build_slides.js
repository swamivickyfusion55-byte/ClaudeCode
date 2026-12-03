// Udaan | Culture & Compliance Week + Advertisement Interventions — refined slides
// Run: node build_slides.js   (requires pptxgenjs)
const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: "Calibri", bodyFontFace: "Calibri" };

const NAVY = "003974", BURG = "97144D", GOLD = "C9A227";
const INK = "1F2937", MUTED = "5B6472", LINE = "D9DEE7", TINT = "F3F5F9", WHITE = "FFFFFF";
const FOOT = "Culture & Compliance Week 2027  |  11-15 January 2027";

// ---------- shared frame: navy header, logo space, footer ----------
function frame(slide, title, num, foot = FOOT) {
  slide.background = { color: WHITE };
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 13.333, h: 1.05, fill: { color: NAVY }, line: { color: NAVY } });
  slide.addText(title, { x: 0.5, y: 0, w: 10.3, h: 1.05, fontSize: 26, bold: true, color: WHITE, valign: "middle", margin: 0, isTextBox: true });
  // Reserved space for the Udaan logo (white tile, top-right) — paste logo here
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 11.13, y: 0.12, w: 1.85, h: 0.95, rectRadius: 0.08,
    fill: { color: WHITE }, line: { color: WHITE }, objectName: "Logo placeholder",
    shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 4, offset: 1.5, angle: 90 } });
  // footer
  slide.addShape(pres.shapes.LINE, { x: 0.5, y: 6.95, w: 12.33, h: 0, line: { color: BURG, width: 1.25 } });
  slide.addText("INTERNAL", { x: 0.5, y: 7.0, w: 2, h: 0.35, fontSize: 10, color: "4A7A3A", margin: 0, valign: "middle", isTextBox: true });
  slide.addText(foot, { x: 3.67, y: 7.0, w: 6, h: 0.35, fontSize: 10, color: MUTED, align: "center", margin: 0, valign: "middle", isTextBox: true });
  slide.addText(`SLIDE ${num}`, { x: 10.83, y: 7.0, w: 2, h: 0.35, fontSize: 10, color: MUTED, align: "right", margin: 0, valign: "middle", isTextBox: true });
}

function keyMessage(slide, text, y) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y, w: 12.33, h: 0.58, rectRadius: 0.06, fill: { color: NAVY }, line: { color: NAVY } });
  slide.addText([
    { text: "KEY MESSAGE   ", options: { bold: true, color: GOLD, fontSize: 12, charSpacing: 1 } },
    { text, options: { color: WHITE, fontSize: 14 } },
  ], { x: 0.75, y, w: 11.9, h: 0.58, valign: "middle", margin: 0, isTextBox: true });
}

// ================= SLIDE 4 : Culture & Compliance Week (circular) =================
{
  const s = pres.addSlide();
  frame(s, "Culture & Compliance Week 2027  :  11-15 January 2027", 4);

  const CX = 6.667, CY = 3.72, R = 1.85;          // ring centre & radius
  const SD = 1.32, CD = 1.8;                        // satellite / centre diameters
  const NAVY_T = "EAF0F7", BURG_T = "F7EBF1", RING = "C9D3E3";

  // dashed orbit through the satellites
  s.addShape(pres.shapes.OVAL, { x: CX - R, y: CY - R, w: 2 * R, h: 2 * R, fill: { color: WHITE, transparency: 100 },
    line: { color: RING, width: 1.25, dashType: "dash" }, objectName: "Orbit" });
  // centre: soft halo + core
  s.addShape(pres.shapes.OVAL, { x: CX - 1.07, y: CY - 1.07, w: 2.14, h: 2.14, fill: { color: NAVY_T }, line: { color: NAVY_T }, objectName: "Halo" });
  s.addShape(pres.shapes.OVAL, { x: CX - CD / 2, y: CY - CD / 2, w: CD, h: CD, fill: { color: NAVY }, line: { color: WHITE, width: 2 }, objectName: "Core",
    shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 6, offset: 2, angle: 90 } });
  s.addText([
    { text: "I choose", options: { breakLine: true } },
    { text: "the right", options: { breakLine: true } },
    { text: "thing", options: {} },
  ], { x: CX - CD / 2 + 0.1, y: CY - CD / 2 + 0.1, w: CD - 0.2, h: CD - 0.2, fontSize: 19, bold: true, color: WHITE,
       align: "center", valign: "middle", margin: 0, lineSpacingMultiple: 0.95, isTextBox: true });

  // [name, purpose, description, angle(deg), tone, callout side]
  const items = [
    ["EMC Video Messages", "Tone from the top", "Short leader messages, videos and emails covering HO and GOs", -90, "N", "R"],
    ["Quiz Wizards 2.0", "Healthy competition", "Inter-department knockout at each office, ending in a grand final", -18, "B", "R"],
    ["Compliance Stories", "Pride in our field teams", "Real workplace moments, told in employees' own words", 54, "N", "R"],
    ["Treasure Hunt", "In-person engagement", "Teams race through compliance clues around the office", 126, "B", "L"],
    ["Nukkad Natak", "In-person engagement", "A street play that brings everyday dilemmas to life", 198, "N", "L"],
  ];
  const CW = 3.55, CH = 1.15;
  items.forEach(([name, purpose, desc, ang, tone, side], i) => {
    const t = ang * Math.PI / 180, x = CX + R * Math.cos(t), y = CY + R * Math.sin(t);
    const main = tone === "N" ? NAVY : BURG, tint = tone === "N" ? NAVY_T : BURG_T;
    s.addShape(pres.shapes.OVAL, { x: x - SD / 2, y: y - SD / 2, w: SD, h: SD, fill: { color: tint }, line: { color: main, width: 1.75 },
      objectName: `Activity ${i + 1}`, shadow: { type: "outer", color: "000000", opacity: 0.12, blur: 5, offset: 1.5, angle: 90 } });
    s.addText(name, { x: x - SD / 2 + 0.12, y: y - SD / 2 + 0.1, w: SD - 0.24, h: SD - 0.2, fontSize: 13, bold: true, color: main,
      align: "center", valign: "middle", margin: 0, isTextBox: true });
    // callout beside the satellite
    const cx = side === "R" ? x + SD / 2 + 0.2 : x - SD / 2 - 0.2 - CW;
    s.addText([
      { text: "PURPOSE", options: { fontSize: 10, bold: true, color: MUTED, charSpacing: 1.5, breakLine: true } },
      { text: purpose, options: { fontSize: 14, bold: true, color: BURG, breakLine: true, paraSpaceAfter: 3 } },
      { text: desc, options: { fontSize: 12, color: INK } },
    ], { x: cx, y: y - CH / 2, w: CW, h: CH, align: side === "R" ? "left" : "right", valign: "middle", margin: 0, isTextBox: true });
  });

  keyMessage(s, "Leadership voice, live engagement, friendly competition and field pride — all in one week.", 6.2);
}

// ================= SLIDE : Advertisements | Regulatory Interventions =================
{
  const s = pres.addSlide();
  frame(s, "Advertisements  |  Regulatory Interventions over last 90 days", 5);

  const cols = [
    { h: "MATTER", w: 2.35, fill: BURG },
    { h: "REGULATORY POSITION & RESPONSE", w: 4.2, fill: NAVY },
    { h: "OUTCOME / CURRENT STATUS", w: 2.6, fill: NAVY },
    { h: "CONTROL ENHANCEMENTS", w: 2.78, fill: NAVY },
  ];
  const gx = 0.13, X = [0.5]; cols.forEach((c, i) => { if (i) X.push(X[i - 1] + cols[i - 1].w + gx); });
  const hy = 1.35, hh = 0.5;
  cols.forEach((c, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X[i], y: hy, w: c.w, h: hh, rectRadius: 0.06, fill: { color: c.fill }, line: { color: c.fill } });
    s.addText(c.h, { x: X[i], y: hy, w: c.w, h: hh, fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle", charSpacing: 0.5, margin: 0, isTextBox: true });
  });

  const bullets = (arr) => arr.map((t, k) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: k < arr.length - 1, paraSpaceAfter: 8 } }));
  const rows = [
    { matter: "IRDAI Observation", sub: "ULIP Give Get advertisements", status: "Response Submitted", sFill: "B07A1E",
      issue: "Past performance and fund/index references appeared more prominent than the insurance product and its nature.",
      resp: "Clarified that regulatory disclosures are available in the creatives & landing pages.",
      out: ["Response submitted on 10th November.", "No further communication received."],
      ctrl: ["Product name, insurance nature, risk disclosures and warnings enhanced.", "Advertisement governance and controls strengthened."] },
    { matter: "ASCI Complaint", sub: "ULIP Give Get advertisements", status: "Closed", sFill: "2E7D4F",
      issue: "Illustrated benefit was not adequately substantiated and misleading.",
      resp: "Clarifications sent to ASCI along with mathematical basis of illustrated benefit claimed. Withdrawal of Ad confirmed.",
      out: ["ASCI has recorded compliance and matter closed."],
      ctrl: ["Disclosure prominence, assumptions and conditions enhanced."] },
  ];
  let y = hy + hh + 0.15; const rh = 1.88;
  rows.forEach((r, ri) => {
    cols.forEach((c, i) => {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X[i], y, w: c.w, h: rh, rectRadius: 0.06,
        fill: { color: i === 0 ? TINT : WHITE }, line: { color: LINE, width: 0.75 } });
    });
    // Matter
    s.addText(r.matter, { x: X[0] + 0.2, y: y + 0.2, w: cols[0].w - 0.4, h: 0.4, fontSize: 16, bold: true, color: NAVY, margin: 0, isTextBox: true });
    s.addText(r.sub, { x: X[0] + 0.2, y: y + 0.62, w: cols[0].w - 0.4, h: 0.55, fontSize: 12, color: MUTED, valign: "top", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X[0] + 0.2, y: y + rh - 0.65, w: cols[0].w - 0.4, h: 0.42, rectRadius: 0.21, fill: { color: r.sFill }, line: { color: r.sFill } });
    s.addText(r.status.toUpperCase(), { x: X[0] + 0.2, y: y + rh - 0.65, w: cols[0].w - 0.4, h: 0.42, fontSize: 11, bold: true, color: WHITE, align: "center", valign: "middle", charSpacing: 1, margin: 0, isTextBox: true });
    // Position & response
    s.addText([
      { text: r.issue, options: { bold: true, color: INK, breakLine: true, paraSpaceAfter: 10 } },
      { text: "Response: ", options: { bold: true, color: BURG } },
      { text: r.resp, options: { color: INK } },
    ], { x: X[1] + 0.22, y: y + 0.2, w: cols[1].w - 0.44, h: rh - 0.4, fontSize: 13, valign: "top", margin: 0, isTextBox: true });
    // Outcome
    const outRuns = [];
    r.out.forEach((o, k) => {
      const last = k === r.out.length - 1;
      const parts = Array.isArray(o) ? o : [{ text: o }];
      parts.forEach((p, pi) => outRuns.push({ text: p.text, options: Object.assign({}, p.options || {},
        { bullet: { indent: 14 }, paraSpaceAfter: 8 }, pi === parts.length - 1 && !last ? { breakLine: true } : {}) }));
    });
    s.addText(outRuns, { x: X[2] + 0.2, y: y + 0.2, w: cols[2].w - 0.4, h: rh - 0.4, fontSize: 13, color: INK, valign: "top", margin: 0, isTextBox: true });
    // Controls
    s.addText(bullets(r.ctrl), { x: X[3] + 0.2, y: y + 0.2, w: cols[3].w - 0.4, h: rh - 0.4, fontSize: 13, color: INK, valign: "top", margin: 0, isTextBox: true });
    y += rh + 0.13;
  });
  keyMessage(s, "Both matters addressed promptly; advertisement disclosures and governance controls strengthened.", y + 0.05);
}


// ================= SLIDE 6 : TEMPLATE — Engagement with Regulator (IFSCA) =================
{
  const s = pres.addSlide();
  frame(s, "Engagement with Regulator  |  IFSCA", 6, "Engagement with Regulator  |  IFSCA");

  // ---- Photo frame (left): gold offset outline + white mat + replaceable picture ----
  const PX = 0.5, PY = 1.4, PW = 6.1, PH = 4.38;
  s.addShape(pres.shapes.RECTANGLE, { x: PX + 0.14, y: PY + 0.14, w: PW, h: PH, fill: { color: WHITE, transparency: 100 },
    line: { color: GOLD, width: 1.5 }, objectName: "Frame accent" });
  s.addShape(pres.shapes.RECTANGLE, { x: PX - 0.08, y: PY - 0.08, w: PW + 0.16, h: PH + 0.16, fill: { color: WHITE },
    line: { color: "D5DCE6", width: 0.75 }, objectName: "Frame mat",
    shadow: { type: "outer", color: "000000", opacity: 0.15, blur: 6, offset: 2, angle: 90 } });
  s.addImage({ path: "photo_placeholder.png", x: PX, y: PY, w: PW, h: PH, objectName: "Photo",
    altText: "Photo placeholder - right-click and choose Change Picture" });

  // ---- Text panel (right): 4 lines ----
  const TX = 7.25, TW = 5.58;
  s.addText("ENGAGEMENT HIGHLIGHTS", { x: TX, y: 1.4, w: TW, h: 0.3, fontSize: 11, bold: true, color: MUTED, charSpacing: 1.5, margin: 0, isTextBox: true });
  s.addText("[Meeting / engagement title  |  date]", { x: TX, y: 1.72, w: TW, h: 0.5, fontSize: 20, bold: true, color: NAVY, margin: 0, isTextBox: true });

  const lines = [
    "Line 1 — add text here",
    "Line 2 — add text here",
    "Line 3 — add text here",
    "Line 4 — add text here",
  ];
  const ry0 = 2.45, rh = 0.84;
  lines.forEach((t, i) => {
    const y = ry0 + i * rh;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: TX, y, w: TW, h: rh - 0.14, rectRadius: 0.08,
      fill: { color: i % 2 ? "F7EBF1" : "EAF0F7" }, line: { color: i % 2 ? "F7EBF1" : "EAF0F7" }, objectName: `Line ${i + 1} panel` });
    s.addShape(pres.shapes.OVAL, { x: TX + 0.17, y: y + (rh - 0.14 - 0.42) / 2, w: 0.42, h: 0.42, fill: { color: i % 2 ? BURG : NAVY }, line: { color: WHITE, width: 1 } });
    s.addText(String(i + 1), { x: TX + 0.17, y: y + (rh - 0.14 - 0.42) / 2, w: 0.42, h: 0.42, fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: TX + 0.75, y, w: TW - 0.95, h: rh - 0.14, fontSize: 14, color: INK, valign: "middle", margin: 0,
      objectName: `Line ${i + 1} text`, isTextBox: true });
  });

  keyMessage(s, "[Key takeaway from the engagement — one line]", 6.2);
}

pres.writeFile({ fileName: "Udaan_Refined_Slides.pptx" }).then(f => console.log("Wrote " + f));
