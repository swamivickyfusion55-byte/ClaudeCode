// Udaan | Culture & Compliance Week + Advertisement Interventions — refined slides
// Run: node build_slides.js   (requires pptxgenjs)
const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: "Calibri", bodyFontFace: "Calibri" };

const NAVY = "1A3566", NAVY2 = "003974", BURG = "7B1935", BURG2 = "97144D", GOLD = "C9A227";
const INK = "1F2937", MUTED = "5B6472", LINE = "D9DEE7", TINT = "F3F5F9", WHITE = "FFFFFF";
const FOOT = "Culture & Compliance Week 2027  |  11-15 January 2027";

// ---------- shared frame: navy header, logo space, footer ----------
function frame(slide, title, num) {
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
  slide.addText(FOOT, { x: 3.67, y: 7.0, w: 6, h: 0.35, fontSize: 10, color: MUTED, align: "center", margin: 0, valign: "middle", isTextBox: true });
  slide.addText(`SLIDE ${num}`, { x: 10.83, y: 7.0, w: 2, h: 0.35, fontSize: 10, color: MUTED, align: "right", margin: 0, valign: "middle", isTextBox: true });
}

function keyMessage(slide, text, y) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y, w: 12.33, h: 0.62, rectRadius: 0.06, fill: { color: NAVY }, line: { color: NAVY } });
  slide.addText([
    { text: "KEY MESSAGE   ", options: { bold: true, color: GOLD, fontSize: 12, charSpacing: 1 } },
    { text, options: { color: WHITE, fontSize: 14 } },
  ], { x: 0.75, y, w: 11.9, h: 0.62, valign: "middle", margin: 0, isTextBox: true });
}

// ================= SLIDE 4 : Culture & Compliance Week =================
{
  const s = pres.addSlide();
  frame(s, "Culture & Compliance Week 2027  :  11-15 January 2027", 4);

  s.addText("Five formats, one week — building a culture where doing the right thing is second nature",
    { x: 0.5, y: 1.3, w: 12.33, h: 0.45, fontSize: 16, italic: true, color: BURG, margin: 0, isTextBox: true });

  const items = [
    ["EMC Video Messages", "Tone from the top", "Short leader messages, videos and emails covering HO and GOs"],
    ["Nukkad Natak", "In-person engagement", "A street play that brings everyday dilemmas to life"],
    ["Treasure Hunt", "In-person engagement", "Teams race through compliance clues around the office"],
    ["Quiz Wizards 2.0", "Healthy competition", "Inter-department knockout at each office, ending in a grand final"],
    ["Compliance Stories", "Pride in our field teams", "Real workplace moments, told in employees' own words"],
  ];
  const n = items.length, gap = 0.25, x0 = 0.5, W = 12.33;
  const cw = (W - gap * (n - 1)) / n, cy = 2.05, ch = 3.85;
  items.forEach(([name, purpose, desc], i) => {
    const x = x0 + i * (cw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: cy, w: cw, h: ch, rectRadius: 0.1,
      fill: { color: TINT }, line: { color: LINE, width: 0.75 }, objectName: `Card ${i + 1}`,
      shadow: { type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 } });
    // numbered badge
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: cy + 0.3, w: 0.62, h: 0.62, fill: { color: i % 2 ? BURG : NAVY }, line: { color: WHITE, width: 1.5 } });
    s.addText(String(i + 1).padStart(2, "0"), { x: x + 0.3, y: cy + 0.3, w: 0.62, h: 0.62, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(name, { x: x + 0.3, y: cy + 1.1, w: cw - 0.5, h: 0.75, fontSize: 18, bold: true, color: NAVY, valign: "top", margin: 0, isTextBox: true });
    s.addText("PURPOSE", { x: x + 0.3, y: cy + 1.9, w: cw - 0.5, h: 0.25, fontSize: 10, bold: true, color: MUTED, charSpacing: 1.5, margin: 0, isTextBox: true });
    s.addText(purpose, { x: x + 0.3, y: cy + 2.15, w: cw - 0.5, h: 0.55, valign: "top", fontSize: 14, bold: true, color: BURG, margin: 0, isTextBox: true });
    s.addShape(pres.shapes.LINE, { x: x + 0.3, y: cy + 2.82, w: 0.5, h: 0, line: { color: GOLD, width: 2 } });
    s.addText(desc, { x: x + 0.3, y: cy + 2.95, w: cw - 0.5, h: 0.8, fontSize: 13, color: INK, valign: "top", margin: 0, isTextBox: true });
  });

  keyMessage(s, "Leadership voice, live engagement, friendly competition and field pride — all in one week.", 6.12);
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

pres.writeFile({ fileName: "Udaan_Refined_Slides.pptx" }).then(f => console.log("Wrote " + f));
