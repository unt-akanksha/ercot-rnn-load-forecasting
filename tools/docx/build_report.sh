#!/bin/sh
# Build the final report: Markdown -> Word, then let Microsoft Word fill in the table of contents.
# Usage: sh tools/docx/build_report.sh [check.pdf]   (optional PDF export for checking the layout)
set -e
cd "$(dirname "$0")/../.."
OUT="$PWD/submission/Tiwari_ERCOT_Final_Report.docx"

NO_FIELD_PROMPT=1 node tools/docx/report_to_docx.js docs/final_report.md "$OUT"

# The docx library marks the TOC field "dirty", which makes Word ask "update fields?" on open and blocks
# scripting. Clear the flag; Word updates the TOC below instead.
python3 - "$OUT" <<'EOF'
import sys, zipfile, shutil, os
src = sys.argv[1]; tmp = src + ".tmp"
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "word/document.xml":
            data = data.replace(b' w:dirty="true"', b"")
        zout.writestr(item, data)
shutil.move(tmp, src)
EOF

PDF_CMD=""
if [ -n "$1" ]; then PDF_CMD="save as d file name \"$1\" file format format PDF"; fi
osascript <<OSA
with timeout of 300 seconds
tell application "Microsoft Word"
  open POSIX file "$OUT"
  delay 5
  set d to document "Tiwari_ERCOT_Final_Report.docx"
  update (table of contents 1 of d)
  save d
  $PDF_CMD
  close d saving no
end tell
end timeout
OSA
echo "built $OUT"
