// Build the final-project presentation (13 slides, ~10 minutes, non-technical audience).
// Data comes from tools/slides/deck_data.json (written by prep_data.py from reports/final/results.json).
// Usage (from the project root):
//   .venv/bin/python tools/slides/prep_data.py
//   NODE_PATH=tools/slides/node_modules node tools/slides/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = path.join(ROOT, "submission", "Tiwari_ERCOT_Final_Presentation.pptx");
const SKILL_THEME = process.env.APPLY_THEME_JS; // path to the pptx skill's apply_theme.js (optional)
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));

const THEME = {
  name: "ERCOT Grid",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "44506A", lt2: "F1F3F7",
    accent1: "F26B21", // electric orange: our model (GRU)
    accent2: "2A9D8F", // teal: ERCOT
    accent3: "FFB703", // amber: heat
    accent4: "8D99AE", // gray: other models
    accent5: "4C8BF5", // cold blue
    accent6: "E63946",
    hlink: "2A9D8F", folHlink: "8D99AE",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Akanksha Tiwari";
pres.title = "Forecasting Tomorrow's Texas Power Demand";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.7, w: 7.6, h: 2.0, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.9, w: 7.6, h: 1.0, fontSize: 22, color: C.accent3, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.7, y: 5.9, w: 7.6, h: 0.8, fontSize: 14, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.dk2, align: "right" },
  objects: [
    { text: { text: "Forecasting Texas power demand · A. Tiwari", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: HEX.accent4, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk1 },
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent4, align: "right" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
});

// ---------- helpers ----------
function numCircle(slide, x, y, d, label, fill = C.accent1, size = 18) {
  slide.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `circle ${label}` });
  slide.addText(label, { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: size, bold: true, color: C.background1, margin: 0, isTextBox: true });
}
function card(slide, x, y, w, h, fill = C.background2, name = "card") {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function stat(slide, x, y, w, big, label, color = C.accent1, bigSize = 54, labelColor = C.text2) {
  slide.addText(big, { x, y, w, h: 1.0, fontFace: THEME.headFontFace, fontSize: bigSize, bold: true, color, margin: 0, valign: "bottom", isTextBox: true });
  slide.addText(label, { x, y: y + 1.05, w, h: 0.9, fontSize: 15, color: labelColor, margin: 0, valign: "top", isTextBox: true });
}
function source(slide, text, color = C.text2) {
  slide.addText(text, { x: 0.6, y: 6.6, w: 12.1, h: 0.3, fontSize: 10, italic: true, color, margin: 0, isTextBox: true });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const quietAxes = {
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  valGridLine: { color: "E3E7EE", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false,
};

// ---------- 1. Title ----------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Forecasting Tomorrow's Texas Power Demand", { placeholder: "title" });
s.addText("Can AI built on public data compete with the grid operator?", { placeholder: "body" });
s.addText("Akanksha Tiwari  ·  ADTA 5560 Recurrent Neural Networks for Sequence Data  ·  December 2026", { placeholder: "byline" });
s.addChart(pres.ChartType.line, [{ name: "Demand", labels: D.peak_week_actual_GW.map((_, i) => String(i)), values: D.peak_week_actual_GW }], {
  x: 8.4, y: 1.6, w: 4.5, h: 3.6, chartColors: [HEX.accent1], lineSize: 3, lineDataSymbol: "none",
  catAxisHidden: true, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
  valAxisMinVal: 50, objectName: "peak week demand line", ...chartText,
});
s.addText("Hourly demand, week of the record peak (July 2026)", { x: 8.4, y: 5.3, w: 4.5, h: 0.4, fontSize: 12, italic: true, color: C.accent4, align: "center", margin: 0, isTextBox: true });
s.addNotes(
  "Hi, I'm Akanksha Tiwari. My project asks a practical question: can an AI model, built only from free public data, forecast tomorrow's electricity demand on the Texas grid well enough to be useful, and how does it compare with the forecast the grid operator, ERCOT, publishes itself? The orange line on the right is real hourly demand during the week of the highest demand hour ever recorded in my data, in July 2026. Every one of those peaks has to be planned the day before. Over the next ten minutes I'll explain why that matters, what I built, what I found, and what I recommend."
);

// ---------- 2. Why it matters ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Every forecast miss costs Texas money", { placeholder: "title" });
const stats2 = [
  ["27M+", "customers on the ERCOT grid, about 90% of Texas load"],
  ["+27%", "growth in average hourly demand from 2019 to 2025"],
  ["91,075", "MWh in the record hour: 6 PM, July 22, 2026"],
];
stats2.forEach(([big, label], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.6, 3.8, 2.6, C.background2, `stat card ${i + 1}`);
  stat(s, x + 0.3, 1.75, 3.2, big, label);
});
card(s, 0.6, 4.55, 12.1, 1.8, C.background2, "too low too high card");
numCircle(s, 0.9, 4.85, 0.55, "↓", C.accent5, 20);
s.addText([{ text: "Forecast too low: ", options: { bold: true } }, { text: "the grid buys expensive emergency power, and in the worst case customers lose power." }],
  { x: 1.65, y: 4.75, w: 10.8, h: 0.75, fontSize: 16, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
numCircle(s, 0.9, 5.6, 0.55, "↑", C.accent1, 20);
s.addText([{ text: "Forecast too high: ", options: { bold: true } }, { text: "power plants are paid to stand by and sit idle." }],
  { x: 1.65, y: 5.5, w: 10.8, h: 0.75, fontSize: 16, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
source(s, "Sources: ERCOT (2025); U.S. EIA Form EIA-930 hourly demand, 2019–2026.");
s.addNotes(
  "Why does this matter? ERCOT runs the grid for more than 27 million Texas customers, and Texas has only limited connections to neighboring grids, so it can't easily borrow power. Each day, power plants and reserves are committed for the next day based on a demand forecast. If the forecast is too low, the grid has to buy expensive emergency power, and in extreme cases, like Winter Storm Uri in 2021, customers lose power. If it's too high, plants are paid to stand by for nothing. And the target keeps moving: demand grew 27% between 2019 and 2025, and a new record was set in July 2026."
);

// ---------- 3. Questions ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Three questions for this project", { placeholder: "title" });
const qs = [
  ["How accurate can an AI forecast be using only free, public data?", "Forecast every hour of tomorrow, using only what is known at 10 AM today."],
  ["Does it beat simpler methods, and the grid operator's own forecast?", "Same data, same effort, same test year for every approach."],
  ["When do forecasts fail, and what should planners do about it?", "Cold snaps, peak hours, and longer horizons."],
];
qs.forEach(([q, sub], i) => {
  const y = 1.65 + i * 1.6;
  numCircle(s, 0.8, y + 0.1, 0.8, String(i + 1), C.accent1, 26);
  s.addText(q, { x: 1.9, y, w: 10.6, h: 0.6, fontSize: 22, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(sub, { x: 1.9, y: y + 0.62, w: 10.6, h: 0.5, fontSize: 16, color: C.text2, margin: 0, valign: "top", isTextBox: true });
});
s.addNotes(
  "I set out to answer three questions. First, how accurate can an AI forecast be if it only uses free public data, and only what is actually known at 10 AM the day before? Second, does it beat simpler, cheaper methods, and how close does it get to the grid operator's own professional forecast? I made sure every approach got the same data, the same tuning effort, and the same test year, so the comparison is fair. Third, when do forecasts fail, and what should planners do about it?"
);

// ---------- 4. Data ----------
pres.addSection({ title: "Data" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
s.addText("Seven and a half years of public data, hour by hour", { placeholder: "title" });
const src4 = [
  ["Electricity demand + ERCOT's forecast", "U.S. Energy Information Administration, every hour since January 2019"],
  ["Actual weather", "Temperature, dew point, humidity in Houston, Dallas, San Antonio, Austin"],
  ["Weather forecasts", "What forecasters actually predicted one and two days ahead, as a planner would have seen it"],
];
src4.forEach(([h, t], i) => {
  const y = 1.7 + i * 1.5;
  numCircle(s, 0.7, y + 0.05, 0.7, String(i + 1), C.accent1, 22);
  s.addText(h, { x: 1.65, y, w: 6.3, h: 0.5, fontSize: 20, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(t, { x: 1.65, y: y + 0.5, w: 6.3, h: 0.75, fontSize: 15, color: C.text2, margin: 0, valign: "top", isTextBox: true });
});
card(s, 8.6, 1.7, 4.1, 4.4, C.text1, "data stat card");
stat(s, 8.95, 1.95, 3.5, "68,660", "hours of demand data, only 1 hour missing", C.accent3, 54, C.background1);
stat(s, 8.95, 4.0, 3.5, "$0", "all sources are free and public", C.accent3, 54, C.background1);
source(s, "Sources: EIA-930 via EIA Open Data API; ERA5 reanalysis and NOAA GFS forecasts via Open-Meteo.");
s.addNotes(
  "Everything I used is free and public. Hourly demand, and ERCOT's own published forecast, come from the U.S. Energy Information Administration: 68,660 hours since January 2019, with only one hour missing. I added weather for the four biggest Texas cities. And, importantly, I added archived weather forecasts: what forecasters actually predicted a day or two ahead. That matters because a real planner never knows tomorrow's actual weather, only the forecast. Using actual weather would make any model look better than it really is."
);

// ---------- 5. Temperature ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
s.addText("Temperature drives demand, and the curve keeps rising", { placeholder: "title" });
s.addChart(pres.ChartType.line, [
  { name: "2019", labels: D.temp_curve.label_F, values: D.temp_curve.y2019_GW },
  { name: "2025", labels: D.temp_curve.label_F, values: D.temp_curve.y2025_GW },
], {
  x: 0.6, y: 1.5, w: 7.9, h: 5.0, chartColors: [HEX.accent4, HEX.accent1], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 6,
  showLegend: true, legendPos: "t", legendFontSize: 13, legendColor: HEX.dk2,
  showValAxisTitle: true, valAxisTitle: "Average demand (GW)", valAxisTitleColor: HEX.dk2, valAxisTitleFontSize: 12,
  showCatAxisTitle: true, catAxisTitle: "Outdoor temperature (4-city average)", catAxisTitleColor: HEX.dk2, catAxisTitleFontSize: 12,
  catAxisLabelFrequency: 3, valAxisMinVal: 30, objectName: "temperature demand chart", ...quietAxes, ...chartText,
});
card(s, 8.9, 1.6, 3.8, 2.2, C.background2, "comfort point card");
s.addText([{ text: "Lowest near 63°F\n", options: { bold: true, fontSize: 20, color: C.text1 } },
  { text: "Air conditioning pushes demand up above it, electric heating below it.", options: { fontSize: 15, color: C.text2 } }],
  { x: 9.15, y: 1.75, w: 3.35, h: 1.9, margin: 0, valign: "top", isTextBox: true });
card(s, 8.9, 4.1, 3.8, 2.2, C.background2, "growth card");
s.addText([{ text: "+11 to 13 GW\n", options: { bold: true, fontSize: 20, color: C.accent1 } },
  { text: "more demand at the same temperature in 2025 than in 2019.", options: { fontSize: 15, color: C.text2 } }],
  { x: 9.15, y: 4.25, w: 3.35, h: 1.9, margin: 0, valign: "top", isTextBox: true });
source(s, "Average hourly demand by 2 °C temperature band, Texas time. 1 GW = 1,000 MWh per hour.");
s.addNotes(
  "The single biggest driver of demand is temperature, and the relationship is a U-shape. Demand is lowest around 63 degrees Fahrenheit; above that, air conditioning pushes it up, and below it, electric heating does. Notice the gap between the gray 2019 line and the orange 2025 line: at the same temperature, Texas now uses 11 to 13 gigawatts more than it did six years ago. So a good forecast has to understand weather and also keep up with growth. My models handle growth by working relative to the most recent week's demand level."
);

// ---------- 6. Fair test ----------
pres.addSection({ title: "Approach" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
s.addText("A fair test: forecast at 10 AM for all of tomorrow", { placeholder: "title" });
const steps6 = [
  ["10 AM, day before", "The forecast is made, just like a real planning desk"],
  ["Only what was known", "Past demand plus the real weather forecast from that morning"],
  ["Predict 24 hours", "Every hour of the next day"],
  ["Score a full unseen year", "Nov 2025 to Oct 2026, 8,448 hours, never used for training"],
];
steps6.forEach(([h, t], i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.8, 2.8, 3.2, C.background2, `step card ${i + 1}`);
  numCircle(s, x + 0.25, 2.05, 0.7, String(i + 1), C.accent1, 22);
  s.addText(h, { x: x + 0.25, y: 2.9, w: 2.35, h: 0.8, fontSize: 19, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText(t, { x: x + 0.25, y: 3.7, w: 2.35, h: 1.2, fontSize: 15, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  if (i < 3) s.addText("›", { x: x + 2.8, y: 3.0, w: 0.3, h: 0.8, fontSize: 32, bold: true, color: C.accent4, align: "center", valign: "middle", margin: 0, isTextBox: true });
});
card(s, 0.6, 5.35, 12.1, 0.95, C.text1, "same rules card");
s.addText("Every approach got the same data, the same tuning effort, and was scored on exactly the same hours.",
  { x: 0.9, y: 5.35, w: 11.5, h: 0.95, fontSize: 17, bold: true, color: C.background1, margin: 0, valign: "middle", isTextBox: true });
s.addNotes(
  "To make the test realistic, every forecast is made at 10 in the morning for all 24 hours of the next day, using only information that existed at that moment, including that morning's weather forecast. I trained the models on 2019 to 2024, tuned them on the following year, and then scored them once on a full year they had never seen: November 2025 to October 2026, 8,448 hours. Every approach played by the same rules, which is what makes the comparison trustworthy."
);

// ---------- 7. Contenders ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
s.addText("Five approaches went head to head", { placeholder: "title" });
const c7 = [
  ["Rule of thumb", "Repeat the most recent value for the same hour", "Free, but blind to weather", C.background2, C.text1],
  ["Statistical model", "Classic time-series model (SARIMAX) with weather terms", "Transparent, but rigid", C.background2, C.text1],
  ["Decision trees", "Popular machine-learning method (LightGBM)", "Fast, but no sense of sequence", C.background2, C.text1],
  ["AI networks with memory", "Recurrent neural networks (LSTM, GRU) read the past week and write tomorrow hour by hour", "Learns daily and weekly rhythms", C.accent1, C.background1],
  ["ERCOT's own forecast", "The grid operator's published day-ahead forecast", "The professional benchmark", C.text1, C.background1],
];
c7.forEach(([h, t, tag, fill, ink], i) => {
  const x = 0.6 + i * 2.46;
  card(s, x, 1.65, 2.26, 4.0, fill, `approach card ${i + 1}`);
  s.addText(h, { x: x + 0.2, y: 1.85, w: 1.86, h: 1.0, fontSize: 18, bold: true, color: ink, margin: 0, valign: "top", isTextBox: true });
  s.addText(t, { x: x + 0.2, y: 2.9, w: 1.86, h: 2.2, fontSize: 14, color: ink, margin: 0, valign: "top", isTextBox: true });
  s.addText(tag, { x: x + 0.2, y: 4.6, w: 1.86, h: 0.9, fontSize: 14, italic: true, bold: true, color: ink, margin: 0, valign: "bottom", isTextBox: true });
});
source(s, "The AI networks are the focus of this course. Each tuned method got the same 8-setting search; AI results average 3 training runs.");
s.addNotes(
  "I compared five approaches, from simplest to most sophisticated. A rule of thumb that repeats the most recent value for the same hour. A classic statistical model with weather terms. Decision trees, a popular machine-learning method. Then the focus of this course: AI networks with memory, called recurrent neural networks. They read the past week of demand and weather like a sentence and then write tomorrow hour by hour. I tested three versions: LSTM, GRU, and an LSTM with attention. And finally ERCOT's own published forecast, the professional benchmark."
);

// ---------- 8. Results ----------
pres.addSection({ title: "Findings" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("The AI network cut forecast errors in half", { placeholder: "title" });
const bars = [
  ["ERCOT's own forecast", D.mae.ercot_DF, HEX.accent2],
  ["AI network (GRU)", D.mae.gru, HEX.accent1],
  ["AI network (LSTM)", D.mae.lstm, "F7A072"],
  ["Decision trees", D.mae.lgbm, HEX.accent4],
  ["Statistical model", D.mae.sarimax, HEX.accent4],
  ["Rule of thumb", D.mae.naive_recent, HEX.accent4],
].reverse(); // horizontal bars plot the first category at the bottom
s.addChart(pres.ChartType.bar, [{ name: "Average miss per hour (MWh)", labels: bars.map((b) => b[0]), values: bars.map((b) => b[1]) }], {
  x: 0.6, y: 1.5, w: 7.6, h: 4.9, barDir: "bar", chartColors: bars.map((b) => b[2]), barGapWidthPct: 45,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", dataLabelColor: HEX.dk1, dataLabelFontSize: 13,
  showLegend: false, valAxisHidden: true, valAxisMaxVal: 3800, catAxisLabelFontSize: 14, objectName: "model error chart",
  ...quietAxes, valGridLine: { style: "none" }, ...chartText,
});
const pct = (a, b) => Math.round((1 - a / b) * 100);
stat(s, 8.7, 1.45, 4.0, `${pct(D.mae.gru, D.mae.naive_recent)}%`, "fewer errors than the rule of thumb", C.accent1, 48);
stat(s, 8.7, 3.0, 4.0, `${pct(D.mae.gru, D.mae.lgbm)}%`, "fewer errors than decision trees", C.accent1, 48);
stat(s, 8.7, 4.55, 4.0, `${pct(D.mae.ercot_DF, D.mae.gru)}%`, "ERCOT's own forecast is still this much more accurate", C.accent2, 48);
source(s, "Average absolute miss per hour (MWh), same 8,448 test hours. The GRU's lead over each approach below it, and ERCOT's lead over the GRU, are statistically significant (Diebold-Mariano test).");
s.addNotes(
  `Here is the main result. The bars show the average miss per hour; shorter is better. The best AI network, the GRU, misses by about ${fmt(D.mae.gru)} megawatt-hours per hour, around 2.7% of demand. That's ${pct(D.mae.gru, D.mae.naive_recent)}% fewer errors than the rule of thumb, and ${pct(D.mae.gru, D.mae.lgbm)}% fewer than decision trees, the strongest non-AI method. All three AI networks beat every non-AI approach, and statistical tests confirm the GRU's lead is real, not luck. But I want to be honest: ERCOT's own forecast is still about ${pct(D.mae.ercot_DF, D.mae.gru)}% more accurate. ERCOT very likely uses data and expertise that the public doesn't have.`
);

// ---------- 9. Value ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("What it's worth: up to 14 TWh less error a year", { placeholder: "title" });
const vNaive = D.annual_GWh.naive_recent - D.annual_GWh.gru;
const vLgbm = D.annual_GWh.lgbm - D.annual_GWh.gru;
const vGap = D.annual_GWh.gru - D.annual_GWh.ercot_DF;
[
  [`${fmt(vNaive / 1000, 1)} TWh`, "less forecast error per year than the rule of thumb", C.accent1],
  [`${fmt(vLgbm / 1000, 1)} TWh`, "less forecast error per year than decision trees", C.accent1],
  [`${fmt(vGap / 1000, 1)} TWh`, "still left on the table compared with ERCOT: the opportunity", C.accent2],
].forEach(([big, label, color], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.6, 3.8, 2.7, C.background2, `value card ${i + 1}`);
  stat(s, x + 0.3, 1.8, 3.2, big, label, color, 48);
});
card(s, 0.6, 4.65, 12.1, 1.7, C.text1, "dollar card");
const PRICE = 38; // $/MWh: 2025 all-in real-time cost of electricity in ERCOT (Potomac Economics, 2026)
s.addText([
  { text: `Up to $${fmt(vNaive * PRICE / 1000)} million a year`, options: { bold: true, fontSize: 26, color: C.accent3, breakLine: true } },
  { text: `is the market value of the error avoided versus the rule of thumb ($${fmt(vLgbm * PRICE / 1000)} million versus decision trees), at ERCOT's 2025 all-in real-time price of $${PRICE}/MWh. An upper bound: a miss usually costs only part of the full price.`, options: { fontSize: 16, color: C.background1 } },
], { x: 0.95, y: 4.75, w: 11.4, h: 1.5, margin: 0, valign: "middle", isTextBox: true });
source(s, `Annual error = average miss × 8,760 hours; test-year demand ${fmt(D.energy_TWh, 1)} TWh. Price: ERCOT Independent Market Monitor, 2025 State of the Market Report (2026).`);
s.addNotes(
  `What is that worth? Add up the misses over a year. Compared with the rule of thumb, the AI network makes about ${fmt(vNaive / 1000, 1)} terawatt-hours less forecast error a year; compared with decision trees, about ${fmt(vLgbm / 1000, 1)} terawatt-hours less. Every megawatt-hour of miss has to be covered later, in the real-time market or by reserves. ERCOT's market monitor reports that power in the real-time market cost about ${PRICE} dollars per megawatt-hour in 2025. At that price, the error avoided is worth up to about ${fmt(vNaive * PRICE / 1000)} million dollars a year versus the rule of thumb, and up to ${fmt(vLgbm * PRICE / 1000)} million versus decision trees. These are upper bounds, because a forecast miss usually costs only part of the full price, but they show the scale. And the ${fmt(vGap / 1000, 1)} terawatt-hour gap to ERCOT is the opportunity still available to a better public-data model.`
);

// ---------- 10. Failures ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("Forecasts fail in cold snaps and at the evening peak", { placeholder: "title" });
const months = Object.keys(D.monthly.gru);
const mLabel = months.map((m) => new Date(`${m}-15`).toLocaleString("en-US", { month: "short" }) + " " + m.slice(2, 4));
s.addChart(pres.ChartType.line, [
  { name: "AI network (GRU)", labels: mLabel, values: months.map((m) => D.monthly.gru[m]) },
  { name: "ERCOT's own forecast", labels: mLabel, values: months.map((m) => D.monthly.ercot_DF[m]) },
], {
  x: 0.6, y: 1.5, w: 7.6, h: 4.9, chartColors: [HEX.accent1, HEX.accent2], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showLegend: true, legendPos: "t", legendFontSize: 13, legendColor: HEX.dk2, valAxisMinVal: 0,
  showValAxisTitle: true, valAxisTitle: "Average miss per hour (MWh)", valAxisTitleColor: HEX.dk2, valAxisTitleFontSize: 12,
  valAxisLabelFormatCode: "#,##0", objectName: "monthly error chart", ...quietAxes, ...chartText,
});
const coldX = Math.round((D.cold.gru.MAE / D.mae.gru) * 10) / 10;
card(s, 8.6, 1.55, 4.1, 1.55, C.background2, "cold card");
s.addText([{ text: `${coldX}× larger errors`, options: { bold: true, fontSize: 19, color: C.accent5, breakLine: true } },
  { text: "in the coldest 5% of hours; the AI and ERCOT both over-predict", options: { fontSize: 15, color: C.text2 } }],
  { x: 8.85, y: 1.65, w: 3.65, h: 1.35, margin: 0, valign: "middle", isTextBox: true });
card(s, 8.6, 3.25, 4.1, 1.55, C.background2, "jan 26 card");
s.addText([{ text: "Jan 26, 2026", options: { bold: true, fontSize: 19, color: C.accent5, breakLine: true } },
  { text: `actual ${fmt(D.jan26.actual / 1000, 1)} GW; AI said ${fmt(D.jan26.gru / 1000, 1)}, ERCOT ${fmt(D.jan26.ercot / 1000, 1)}`, options: { fontSize: 15, color: C.text2 } }],
  { x: 8.85, y: 3.35, w: 3.65, h: 1.35, margin: 0, valign: "middle", isTextBox: true });
card(s, 8.6, 4.95, 4.1, 1.45, C.background2, "peak card");
s.addText([{ text: "4 to 6 PM", options: { bold: true, fontSize: 19, color: C.accent1, breakLine: true } },
  { text: "the daily peak is the hardest time to forecast", options: { fontSize: 15, color: C.text2 } }],
  { x: 8.85, y: 5.0, w: 3.65, h: 1.35, margin: 0, valign: "middle", isTextBox: true });
source(s, "Test year Nov 2025 to Oct 2026. Coldest 5% of hours: 4-city average at or below 44°F (6.6 °C). Jan 26 values are daily averages.");
s.addNotes(
  `Where do forecasts go wrong? The AI network tracks ERCOT's pattern across the year, but its worst months are January and June. Cold snaps are the biggest problem: in the coldest 5% of hours, errors are about ${coldX} times larger than normal, and both the AI network and ERCOT predict too much demand. On January 26, 2026, actual demand averaged ${fmt(D.jan26.actual / 1000, 1)} gigawatts, while the AI predicted ${fmt(D.jan26.gru / 1000, 1)} and ERCOT ${fmt(D.jan26.ercot / 1000, 1)}. The late-afternoon peak, around 4 to 6 PM, is also the hardest time of day, and it is exactly when the grid is most stretched.`
);

// ---------- 11. Weather ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("Weather forecasts matter more than the model", { placeholder: "title" });
const wx = [
  ["Perfect weather\n(hindsight)", D.mae_actualwx.lstm, HEX.accent4],
  ["Real weather\nforecast", D.mae.lstm, HEX.accent1],
  ["No weather\ninput", D.wa_lstm_day1, HEX.dk2],
];
s.addChart(pres.ChartType.bar, [{ name: "Average miss per hour (MWh)", labels: wx.map((b) => b[0]), values: wx.map((b) => b[1]) }], {
  x: 0.6, y: 1.5, w: 6.6, h: 4.9, barDir: "col", chartColors: wx.map((b) => b[2]), barGapWidthPct: 55,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", dataLabelColor: HEX.dk1, dataLabelFontSize: 14,
  showLegend: false, valAxisHidden: true, valAxisMaxVal: 3400, catAxisLabelFontSize: 14, objectName: "weather input chart",
  ...quietAxes, valGridLine: { style: "none" }, ...chartText,
});
const wxCut = Math.round((1 - D.mae.lstm / D.wa_lstm_day1) * 100);
const waGain = Math.round((1 - D.week_ahead.wa_lstm / D.week_ahead.wa_naive_recent) * 100);
stat(s, 7.7, 1.45, 5.0, `${wxCut}%`, "fewer errors when the AI gets the day-ahead weather forecast", C.accent1, 48);
stat(s, 7.7, 3.0, 5.0, `${fmt(D.mae.lstm - D.mae_actualwx.lstm)} MWh`, "of each hour's miss comes from weather forecast errors alone", C.accent1, 48);
stat(s, 7.7, 4.55, 5.0, `${waGain}%`, "AI's edge over the rule of thumb a week ahead, with no weather forecast", C.text2, 48);
source(s, "Same LSTM design and next-day hours; the no-weather version is the week-ahead model (its day-1 error), trained without weather inputs.");
s.addNotes(
  `The biggest lever turned out to be the weather input, not the model. Taking the same type of AI network: with no weather information, its next-day miss is about ${fmt(D.wa_lstm_day1)} megawatt-hours per hour. Give it that morning's weather forecast and the miss drops ${wxCut}%. With perfect hindsight weather it would drop further still, so about ${fmt(D.mae.lstm - D.mae_actualwx.lstm)} megawatt-hours of each hour's miss comes from weather forecast errors alone. I also tried forecasting a full week ahead without weather forecasts, and there the AI was only ${waGain}% better than the rule of thumb. Beyond two days, the missing weather forecast matters more than the model.`
);

// ---------- 12. Recommendations ----------
pres.addSection({ title: "Recommendations" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Recommendations" });
s.addText("Recommendations", { placeholder: "title" });
const recs = [
  ["Adopt", "Energy retailers, traders, and analysts without operator data should use an AI network (GRU) fed with daily weather forecasts: the most accurate public-data option tested."],
  ["Invest in weather", "Buy or build better and longer-range weather forecasts. It is the single biggest lever, and the key to useful week-ahead planning."],
  ["Plan for cold snaps", "Flag very cold days for human review and extra margin; the AI network and ERCOT's forecast both over-predict them."],
  ["Keep improving", "Retrain as demand grows, average several training runs, and add high/low ranges so reserve planners see the uncertainty."],
];
recs.forEach(([h, t], i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 6.15, y = 1.6 + row * 2.45;
  card(s, x, y, 5.95, 2.2, C.background2, `recommendation card ${i + 1}`);
  numCircle(s, x + 0.3, y + 0.3, 0.7, String(i + 1), C.accent1, 22);
  s.addText(h, { x: x + 1.2, y: y + 0.3, w: 4.5, h: 0.7, fontSize: 20, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(t, { x: x + 1.2, y: y + 1.0, w: 4.5, h: 1.1, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true });
});
source(s, "Limits: one test year; the 10 AM forecast time is an assumption, since ERCOT does not publish when its forecast is made.");
s.addNotes(
  "So what should be done? First, adopt: anyone who forecasts Texas demand without the operator's internal data, such as retail electricity providers, traders, or analysts, should use an AI network like the GRU, fed with daily weather forecasts. It was the most accurate public-data option I tested. Second, invest in weather forecasts; they are the biggest lever, especially for planning more than two days out. Third, plan for cold snaps: flag very cold days for human review, because both the AI network and ERCOT's forecast over-predict them. Fourth, keep improving: retrain as demand grows, average several training runs, and publish high and low ranges so planners can see the uncertainty. One caution: this is one test year, and ERCOT's forecast time is my assumption."
);

// ---------- 13. Takeaways ----------
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Conclusion" });
s.addText("Key takeaways", { placeholder: "title" });
const take = [
  ["AI built from free public data works.", `It cut forecast errors by ${pct(D.mae.gru, D.mae.naive_recent)}% versus the rule of thumb and beat every standard alternative.`],
  ["The grid operator is still ahead.", `ERCOT's forecast is ${pct(D.mae.ercot_DF, D.mae.gru)}% more accurate; closing that gap is the business opportunity.`],
  ["The next gains are in weather and cold snaps.", `Imperfect weather forecasts add ${Math.round((D.mae.gru / D.mae_actualwx.gru - 1) * 100)}% to the AI's error; all forecasts are weakest in the cold.`],
];
// Bottom line about the method itself (the course topic: recurrent neural networks)
card(s, 0.6, 1.4, 12.1, 0.85, C.text2, "bottom line banner");
s.addText([
  { text: "Bottom line: ", options: { bold: true, color: C.accent3 } },
  { text: "AI that reads demand hour by hour, as a sequence, wins when it gets good inputs like weather forecasts. Better data beats a fancier network.", options: { color: C.background1 } },
], { x: 0.85, y: 1.4, w: 11.6, h: 0.85, fontSize: 18, margin: 0, valign: "middle", isTextBox: true, objectName: "bottom line" });
take.forEach(([h, t], i) => {
  const y = 2.55 + i * 1.25;
  numCircle(s, 0.8, y + 0.1, 0.8, String(i + 1), C.accent1, 26);
  s.addText(h, { x: 1.9, y, w: 10.6, h: 0.6, fontSize: 24, bold: true, color: C.background1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(t, { x: 1.9, y: y + 0.62, w: 10.6, h: 0.5, fontSize: 17, color: C.background2, margin: 0, valign: "top", isTextBox: true });
});
s.addText("Thank you  ·  Questions?", { x: 0.6, y: 6.35, w: 12.1, h: 0.55, fontFace: THEME.headFontFace, fontSize: 24, bold: true, color: C.accent3, margin: 0, isTextBox: true });
s.addNotes(
  `To wrap up, the bottom line about the method: AI networks that read demand hour by hour, as a sequence, beat the standard methods, but only when they get good inputs like weather forecasts. Better data beats a fancier network. Beyond that, three things to remember. One: an AI network built only from free public data works. It cut forecast errors by ${pct(D.mae.gru, D.mae.naive_recent)}% compared with a simple rule of thumb and beat every standard alternative in a fair, statistically tested comparison. Two: the grid operator is still ahead by about ${pct(D.mae.ercot_DF, D.mae.gru)}%, and closing that gap is the opportunity for anyone who forecasts demand without ERCOT's internal data. Three: the next gains are not in a fancier model but in better weather forecasts and better planning for cold snaps. Thank you for listening.`
);

pres.writeFile({ fileName: OUT }).then(async (f) => {
  if (SKILL_THEME) {
    const { applyTheme } = require(SKILL_THEME);
    await applyTheme(f, THEME);
  }
  console.log("wrote", f);
});
