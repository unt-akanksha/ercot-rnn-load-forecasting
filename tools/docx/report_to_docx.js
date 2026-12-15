// Convert docs/final_report.md to the final report in Word format (course formatting rules):
// Times New Roman 12 pt, double-spaced body, 1-inch margins, front page with title, author, and abstract,
// table of contents, numbered equations, embedded figures, APA reference list with hanging indents.
//
// Markdown subset: "% key: value" front matter (title, author, course, date); "## Abstract" (front page);
// "<!-- toc -->"; "## " / "### " headings; paragraphs; **bold**, *italic*, `code`; pipe tables;
// "**Table n.** caption" lines; "Note. ..." lines after tables; "- " bullets; "1. " numbered items;
// "![caption](image.png)"; "$$ equation $$ (n)" lines with _sub, _{sub}, ^{sup}.
// Usage: node tools/docx/report_to_docx.js docs/final_report.md submission/Tiwari_ERCOT_Final_Report.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, ImageRun, LevelFormat, Footer, PageNumber, BorderStyle, TableOfContents, PageBreak,
  TabStopType,
} = require("docx");

const [, , inPath, outPath] = process.argv;
const root = path.resolve(path.dirname(inPath), "..");
const lines = fs.readFileSync(inPath, "utf8").split("\n");

const FONT = "Times New Roman";
const BODY = 24; // half-points: 12 pt
const SMALL = 24; // tables and table notes: also 12 pt (course rule: Times Roman 12 throughout)
const DOUBLE = 480; // line spacing in 240ths of a line
const SINGLE = 240;
const CONTENT_W = 9360; // 6.5 in in DXA (US Letter, 1 in margins)

// ---------- inline formatting ----------
// Sub/superscripts: x_t, x_{t-1}, x^{2}. URLs are left untouched.
function scriptRuns(text, base) {
  const out = [];
  const re = /_\{([^}]+)\}|\^\{([^}]+)\}|_([A-Za-z0-9])/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    if (m[2] !== undefined) out.push(new TextRun({ ...base, text: m[2], superScript: true }));
    else out.push(new TextRun({ ...base, text: m[1] !== undefined ? m[1] : m[3], subScript: true }));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}

function plainRuns(text, base, scripts) {
  if (!scripts) return [new TextRun({ ...base, text })];
  const out = [];
  const parts = text.split(/(https?:\/\/\S+)/);
  parts.forEach((p, k) => {
    if (!p) return;
    if (k % 2 === 1) out.push(new TextRun({ ...base, text: p }));
    else out.push(...scriptRuns(p, base));
  });
  return out;
}

function runs(text, size = BODY, extra = {}, scripts = true) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  const base = { font: FONT, size, ...extra };
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(...plainRuns(text.slice(last, m.index), base, scripts));
    const t = m[0];
    if (t.startsWith("**")) out.push(...plainRuns(t.slice(2, -2), { ...base, bold: true }, scripts));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Courier New", size: size - 2, ...extra }));
    else out.push(...plainRuns(t.slice(1, -1), { ...base, italics: true }, scripts));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(...plainRuns(text.slice(last), base, scripts));
  return out;
}

// ---------- block builders ----------
const NUMERIC = /^[-−+]?[\d,.]+(\s*[%×±].*)?$|^[<≥≤>]\s*[\d.]+|^\*\*[-\d,.]+%?\*\*$|^[\d.]+ × 10/;

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const header = cells[0];
  const body = cells.slice(2);
  const n = header.length;
  const clean = (c) => (c || "").replace(/[*`]/g, "");
  const len = Array.from({ length: n }, (_, i) => Math.max(5,
    ...clean(header[i]).split(/\s+/).map((w) => w.length + 1),
    ...body.map((r) => Math.min(clean(r[i]).length + 1, 48))));
  const total = len.reduce((a, b) => a + b, 0);
  const widths = len.map((l) => Math.floor((l / total) * CONTENT_W));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const last = body.length - 1;
  const mk = (r, isHead, k = -1) => new TableRow({
    tableHeader: isHead,
    cantSplit: true,
    children: r.map((c, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders,
      shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E6E6" } : undefined,
      margins: { top: 30, bottom: 30, left: 60, right: 60 },
      children: [new Paragraph({
        alignment: !isHead && i > 0 && NUMERIC.test(c) ? AlignmentType.RIGHT : AlignmentType.LEFT,
        spacing: { line: SINGLE },
        keepNext: k !== last, // keep the whole table on one page
        children: runs(isHead ? c : c.replace(/^(\*\*)?-(?=\d)/, "$1\u2212").replace(/ × /g, "\u00a0×\u00a0"),
          SMALL, isHead ? { bold: true } : {}, false),
      })],
    })),
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: [mk(header, true), ...body.map((r, k) => mk(r, false, k))],
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

const bodyPara = (text, refs) => new Paragraph({
  children: runs(text, BODY, {}, !refs),
  spacing: { line: DOUBLE, before: 0, after: 0 },
  indent: refs ? { left: 720, hanging: 720 } : { firstLine: 720 },
});

// ---------- parse ----------
const meta = {};
const children = [];
let i = 0;
let numBlock = 0;
let prevNumbered = false;
let inRefs = false;

while (i < lines.length) {
  const line = lines[i];
  if (!line.trim()) { i++; continue; }
  const fm = line.match(/^% (\w+): (.*)$/);
  if (fm) { meta[fm[1]] = fm[2]; i++; continue; }
  const isNumLine = /^\d+\. /.test(line);
  if (isNumLine && !prevNumbered) numBlock++;
  prevNumbered = isNumLine;

  if (line.trim() === "## Abstract") {
    // Front page: title block, then the abstract
    children.push(new Paragraph({ spacing: { before: 1440, after: 240, line: SINGLE }, alignment: AlignmentType.CENTER,
      children: runs(meta.title || "", BODY, { bold: true }, false) }));
    for (const k of ["author", "course", "date"]) {
      if (meta[k]) children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: DOUBLE }, children: runs(meta[k], BODY, {}, false) }));
    }
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 360, line: DOUBLE }, children: runs("Abstract", BODY, { bold: true }, false) }));
    i++;
    let text = "";
    while (i < lines.length && !lines[i].startsWith("<!--") && !lines[i].startsWith("## ")) text += " " + lines[i++].trim();
    children.push(new Paragraph({ spacing: { line: DOUBLE }, children: runs(text.trim()) }));
    continue;
  }
  if (line.trim() === "<!-- toc -->") {
    children.push(new Paragraph({ children: [new PageBreak()] }));
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs("Table of Contents", BODY, { bold: true }, false) }));
    children.push(new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }));
    children.push(new Paragraph({ children: [new PageBreak()] }));
    i++; continue;
  }
  if (line.startsWith("## ")) {
    const title = line.slice(3).trim();
    inRefs = title === "References";
    const newPage = inRefs || title.startsWith("Appendix A");
    children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: newPage, children: runs(title, BODY, { bold: true }, false) }));
    i++; continue;
  }
  if (line.startsWith("### ")) {
    children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(line.slice(4).trim(), BODY, { bold: true }, false) }));
    i++; continue;
  }
  if (line.startsWith("|")) {
    const rows = [];
    while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
    children.push(table(rows));
    // Optional "Note." line directly after the table
    let j = i;
    while (j < lines.length && !lines[j].trim()) j++;
    if (j < lines.length && lines[j].startsWith("Note.")) {
      let text = lines[j++].trim();
      while (j < lines.length && lines[j].trim() && !/^(#|\||- |\d+\. |!\[|\$\$|\*\*Table)/.test(lines[j])) text += " " + lines[j++].trim();
      children.push(new Paragraph({ spacing: { before: 60, after: 240, line: SINGLE }, children: runs(text.replace(/^Note\./, "*Note.*"), SMALL) }));
      i = j;
    } else {
      children.push(new Paragraph({ spacing: { after: 240, line: SINGLE } }));
    }
    continue;
  }
  if (/^\*\*Table \d+\.\*\*/.test(line)) {
    children.push(new Paragraph({ keepNext: true, spacing: { before: 240, after: 120, line: SINGLE }, children: runs(line.trim(), BODY, {}, false) }));
    i++; continue;
  }
  const eq = line.match(/^\$\$ (.*) \$\$\s*(\(\d+\))?\s*$/);
  if (eq) {
    children.push(new Paragraph({
      tabStops: [{ type: TabStopType.CENTER, position: CONTENT_W / 2 }, { type: TabStopType.RIGHT, position: CONTENT_W }],
      spacing: { before: 120, after: 120, line: SINGLE * 1.5 },
      children: [new TextRun({ text: "\t", font: FONT, size: BODY }), ...scriptRuns(eq[1].replace(/ {3}/g, "\u2003"), { font: FONT, size: BODY }),
        new TextRun({ text: "\t" + (eq[2] || ""), font: FONT, size: BODY })],
    }));
    i++; continue;
  }
  const img = line.match(/^!\[(.*)\]\((.*)\)$/);
  if (img) {
    const file = path.join(root, img[2]);
    const { w, h } = pngSize(file);
    const width = 576; // px at 96 dpi = 6 in
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 240, line: SINGLE },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round((h / w) * width) } })] }));
    const cap = img[1].match(/^(Figure \d+\.)\s*(.*)$/);
    children.push(new Paragraph({ spacing: { before: 60, after: 240, line: SINGLE },
      children: cap ? [...runs(`**${cap[1]}** `, BODY, {}, false), ...runs(cap[2], BODY, {}, false)] : runs(img[1]) }));
    i++; continue;
  }
  const bullet = line.match(/^- (.*)$/);
  const num = line.match(/^(\d+)\. (.*)$/);
  if (bullet || num) {
    let text = bullet ? bullet[1] : num[2];
    i++;
    while (i < lines.length && /^ {2,}\S/.test(lines[i])) text += " " + lines[i++].trim();
    children.push(new Paragraph({
      numbering: bullet ? { reference: "bullets", level: 0 } : { reference: "numbers", level: 0, instance: numBlock },
      children: runs(text), spacing: { line: DOUBLE },
    }));
    continue;
  }
  // Paragraph: join consecutive plain lines
  let text = line.trim();
  i++;
  while (i < lines.length && lines[i].trim() && !/^(#|\||- |\d+\. |!\[|\$\$|<!--|\*\*Table \d)/.test(lines[i])) text += " " + lines[i++].trim();
  children.push(bodyPara(text, inRefs));
}

const heading = (id, name, align) => ({
  id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: FONT, size: BODY, bold: true, color: "000000" },
  paragraph: { alignment: align, spacing: { before: 240, after: 0, line: DOUBLE }, keepNext: true, keepLines: true },
});

const doc = new Document({
  creator: meta.author || "",
  title: meta.title || "",
  features: { updateFields: !process.env.NO_FIELD_PROMPT },
  styles: {
    default: { document: { run: { font: FONT, size: BODY }, paragraph: { spacing: { line: DOUBLE } } } },
    paragraphStyles: [heading("Heading1", "Heading 1", AlignmentType.CENTER), heading("Heading2", "Heading 2", AlignmentType.LEFT),
      // Table of contents entries: single-spaced so the contents fit on one page
      { id: "TOC1", name: "toc 1", basedOn: "Normal", next: "Normal", paragraph: { spacing: { line: SINGLE, before: 0, after: 0 } } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", next: "Normal", paragraph: { spacing: { line: SINGLE, before: 0, after: 0 }, indent: { left: 360 } } }],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: BODY })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(outPath, buf);
  console.log(`Wrote ${outPath} (${(buf.length / 1024).toFixed(0)} KB)`);
});
