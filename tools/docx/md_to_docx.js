// Convert docs/proposal.md (a small markdown subset) to a formatted Word document.
// Supports: # title, ## headings, paragraphs, **bold**, *italic*, `code`, pipe tables,
// "- " bullets, "1. " numbered items (with indented continuation lines), ![caption](image.png), ---.
// Usage: node tools/docx/md_to_docx.js docs/proposal.md submission/proposal.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, ImageRun, LevelFormat, Footer, PageNumber, BorderStyle,
} = require("docx");

const [, , inPath, outPath] = process.argv;
const root = path.resolve(path.dirname(inPath), "..");
const lines = fs.readFileSync(inPath, "utf8").split("\n");

const FONT = "Calibri";
const BODY = 22; // half-points (11 pt)
const TABLE = 17; // 8.5 pt
const CONTENT_W = 9360; // 6.5 in in DXA (US Letter, 1 in margins)

function runs(text, size = BODY, extra = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size, ...extra }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size, ...extra }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: size - 2, ...extra }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size, ...extra }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size, ...extra }));
  return out;
}

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const header = cells[0];
  const body = cells.slice(2); // skip |---| row
  const n = header.length;
  // Column widths proportional to content length, with a floor, summing to CONTENT_W
  const len = Array.from({ length: n }, (_, i) =>
    Math.max(6, ...[header, ...body].map((r) => Math.min((r[i] || "").replace(/[*`]/g, "").length, 60))));
  const total = len.reduce((a, b) => a + b, 0);
  const widths = len.map((l) => Math.floor((l / total) * CONTENT_W));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const mk = (r, isHead) => new TableRow({
    tableHeader: isHead,
    children: r.map((c, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders,
      shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "E8EEF5" } : undefined,
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ children: runs(c, TABLE, isHead ? { bold: true } : {}) })],
    })),
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: [mk(header, true), ...body.map((r) => mk(r, false))],
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

const children = [];
let i = 0;
let numBlock = 0; // each numbered list restarts at 1
let prevNumbered = false;
const para = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 }, ...opts });

while (i < lines.length) {
  const line = lines[i];
  if (!line.trim()) { i++; continue; }
  const isNumLine = /^\d+\. /.test(line);
  if (isNumLine && !prevNumbered) numBlock++;
  prevNumbered = isNumLine;
  if (line.startsWith("# ")) {
    children.push(new Paragraph({ children: runs(line.slice(2), 32, { bold: true, color: "1F3864" }), spacing: { after: 120 } }));
    i++; continue;
  }
  if (line.startsWith("## ")) {
    children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(line.slice(3), 26, { bold: true, color: "1F3864" }), spacing: { before: 280, after: 120 } }));
    i++; continue;
  }
  if (line.trim() === "---") {
    children.push(new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "1F3864", space: 1 } }, spacing: { after: 160 } }));
    i++; continue;
  }
  if (line.startsWith("|")) {
    const rows = [];
    while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 120 } }));
    continue;
  }
  const img = line.match(/^!\[(.*)\]\((.*)\)$/);
  if (img) {
    const file = path.join(root, img[2]);
    const { w, h } = pngSize(file);
    const width = 600; // px at 96 dpi = 6.25 in
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round((h / w) * width) } })] }));
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: runs(img[1], 18, { italics: true, color: "595959" }), spacing: { after: 200 } }));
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
      children: runs(text), spacing: { after: 80, line: 264 },
    }));
    continue;
  }
  // Paragraph: join consecutive plain lines
  let text = line.trim();
  i++;
  while (i < lines.length && lines[i].trim() && !/^(#|\||- |\d+\. |!\[|---)/.test(lines[i])) text += " " + lines[i++].trim();
  children.push(para(text));
}

const doc = new Document({
  creator: "Akanksha Tiwari",
  title: "Project Proposal: ERCOT demand forecasting with RNNs",
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "7F7F7F" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(outPath, buf);
  console.log(`Wrote ${outPath} (${(buf.length / 1024).toFixed(0)} KB)`);
});
