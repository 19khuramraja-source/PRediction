const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  LevelFormat, PageBreak, convertInchesToTwip,
} = require("docx");
const fs = require("fs");

const INK = "1A1A1A", ACCENT = "0C447C", MUTED = "5F5E5A", LIGHT = "E6F1FB";

const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 140 }, children: [new TextRun({ text: t, color: ACCENT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 220, after: 100 }, children: [new TextRun({ text: t, color: INK })] });
const P = (runs, opts = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, ...opts, children: runs.map(r => typeof r === "string" ? new TextRun({ text: r }) : new TextRun(r)) });
const B = (runs) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80, line: 264 }, children: runs.map(r => typeof r === "string" ? new TextRun({ text: r }) : new TextRun(r)) });

const statCell = (num, label) => new TableCell({
  width: { size: 3120, type: WidthType.DXA },
  shading: { type: ShadingType.CLEAR, fill: LIGHT },
  margins: { top: 140, bottom: 140, left: 160, right: 160 },
  borders: noBorders(),
  children: [
    new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: num, bold: true, size: 30, color: ACCENT })] }),
    new Paragraph({ children: [new TextRun({ text: label, size: 17, color: MUTED })] }),
  ],
});
function noBorders() {
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  return { top: none, bottom: none, left: none, right: none };
}
const statRow = (cells) => new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [3120, 3120, 3120],
  borders: noBorders(),
  rows: [new TableRow({ children: cells })],
});

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 200 } } } }],
    }],
  },
  styles: {
    default: {
      document: { run: { font: "Calibri", size: 21, color: INK } },
      heading1: { run: { font: "Calibri", size: 30, bold: true }, paragraph: { spacing: { before: 280, after: 140 } } },
      heading2: { run: { font: "Calibri", size: 24, bold: true }, paragraph: { spacing: { before: 220, after: 100 } } },
    },
  },
  sections: [{
    properties: { page: { margin: { top: convertInchesToTwip(0.8), bottom: convertInchesToTwip(0.8), left: convertInchesToTwip(0.9), right: convertInchesToTwip(0.9) } } },
    children: [
      // ---------- PAGE 1: proposition ----------
      new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "FUTUREFRAME", bold: true, size: 40, color: ACCENT })] }),
      new Paragraph({ spacing: { after: 260 }, children: [new TextRun({ text: "Predictive safety intelligence for rail and strategic roads", size: 26, color: MUTED })] }),

      P([{ text: "Today's camera and radar systems tell control rooms what has already happened: a person is on the crossing, a vehicle has stopped in a live lane. FutureFrame is a video-analytics layer that runs on the CCTV you already own and answers a different question: ", size: 22 }, { text: "what is about to happen", bold: true, size: 22 }, { text: " — seconds before it does, with a plain-English rationale attached to every alert.", size: 22 }]),

      H2("What it does"),
      B([{ text: "Predicts intent, not just presence. ", bold: true }, "Tracks every person and vehicle in view, estimates what each is about to do (commit to a crossing, fail to stop, enter a live lane) and how likely, updating many times per second."]),
      B([{ text: "Quantifies near misses automatically. ", bold: true }, "Every predicted conflict is logged with timestamp, risk score, time-to-interaction and rationale — turning anecdote into a continuous surrogate-safety dataset per site."]),
      B([{ text: "Explains every alert. ", bold: true }, "\u201CRisk 92% — user committed to cross while warnings active; approaching train 9 s out; required stopping distance exceeded.\u201D No black boxes: each event is auditable, which is what safety-case and coroner processes demand."]),

      H2("Why it can be deployed immediately"),
      B([{ text: "No new hardware. ", bold: true }, "Software overlay on existing CCTV feeds — crossing cameras, motorway network cameras — processed at the edge or in your data centre."]),
      B([{ text: "No integration with signalling or control systems. ", bold: true }, "It starts life as passive, advisory analytics: nothing it does can affect train movements or traffic signals, so it sits outside signalling and control-system approval processes entirely."]),
      B([{ text: "Evidence before exposure. ", bold: true }, "The first phase runs on recorded footage you already hold. Zero operational risk, and the output — a quantified near-miss and risk profile per site — is a report your teams can act on regardless of whether the system goes live."]),
      B([{ text: "Privacy by design. ", bold: true }, "Analysis is at trajectory level; no facial recognition, no number-plate reading, no biometric data retained."]),

      P([{ text: "The following pages set out the specific propositions for rail infrastructure operators and for strategic road operators, and a 30-day pilot structure designed to produce decision-grade evidence with no operational dependency.", italics: true, color: MUTED }], { spacing: { before: 160, after: 0 } }),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 2: RAIL ----------
      H1("Rail: predictive level crossing and trespass intelligence"),

      statRow([
        statCell("8", "accidental pedestrian deaths at level crossings in 2025–26 — an 11-year high"),
        statCell("457 of 467", "level crossing near misses with trains involved pedestrians (2024–25)"),
        statCell("1m+ minutes", "of train delays in a year caused by people straying onto the tracks"),
      ]),
      P([{ text: "Network Rail's own 2025 behavioural research concluded there are no simple or low-cost interventions left to eliminate risk at passive crossings. Engineering upgrades (MSLs, barriers, closure) cost six to seven figures per crossing and take years to prioritise across ~6,000 crossings. The binding constraint is knowing which crossings are deteriorating, and intervening in the seconds before an incident.", color: MUTED, size: 19 }], { spacing: { before: 140, after: 160 } }),

      H2("What FutureFrame does at a crossing"),
      B([{ text: "Predicts commitment before it happens. ", bold: true }, "Detects the approach-and-hesitate, weave-around, and distracted-user patterns that precede a violation, and estimates the probability a user will enter the crossing while warnings are active — including second-train-coming exposure."]),
      B([{ text: "Continuous near-miss capture for risk ranking. ", bold: true }, "Today near misses are known only when a driver reports one. FutureFrame logs every predicted conflict with severity and rationale, producing an objective, per-crossing risk trend — direct evidence for ALCRM re-ranking and for enhancement or closure business cases."]),
      B([{ text: "Deterioration alerts. ", bold: true }, "A crossing whose weekly predicted-conflict rate doubles is flagged to the route level crossing manager before it appears in incident statistics."]),
      B([{ text: "Trespass and platform-end prediction. ", bold: true }, "The same engine flags lineside access-point approach behaviour and platform-end loitering-to-descent patterns at stations."]),

      H2("Fit with rail assurance"),
      B(["Advisory analytics only in initial deployments: no interface to signalling, no effect on train movements — outside signalling approvals."]),
      B(["Every alert carries a machine-readable rationale: an auditable evidence trail aligned with RAIB investigation and coroner-inquest expectations."]),
      B(["Deploys on existing crossing CCTV and station cameras; edge processing available where bandwidth is constrained."]),

      P([{ text: "Who this is for: ", bold: true }, "route-level crossing managers, route safety directors, and community safety teams — and the national level crossing and trespass programmes that fund them."]),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 3: HIGHWAYS ----------
      H1("Strategic roads: predicting live-lane risk before the stop"),

      statRow([
        statCell("Reactive", "radar SVD alerts only after a vehicle has already stopped in a live lane"),
        statCell("3\u00D7", "higher risk of death or serious injury when a breakdown occurs in a live lane without a hard shoulder"),
        statCell("23%", "of drivers trust that the highways authority can identify a stopped vehicle and respond (RAC)"),
      ]),
      P([{ text: "The regulator has repeatedly pressed for stopped vehicle detection performance to improve, and a CCTV video-analytics trial was found to deliver useful alerts to operators before the approach was shelved — with motoring organisations publicly calling for CCTV analytics as a belt-and-braces layer alongside radar. FutureFrame is that layer, with prediction added.", color: MUTED, size: 19 }], { spacing: { before: 140, after: 160 } }),

      H2("What FutureFrame does on the network"),
      B([{ text: "Predicts the stop before the vehicle is stationary. ", bold: true }, "Deceleration signatures, lane drift, hazard-light behaviour and speed differential identify a vehicle that is about to stop in a live lane — buying operators the seconds that matter for signal setting and Red X protection, and providing independent cross-checking of radar SVD."]),
      B([{ text: "Predicts people on the carriageway. ", bold: true }, "Occupants leaving a stricken vehicle are the highest-severity scenario on all-lane-running sections. FutureFrame flags door-opening and pedestrian-emergence probability at a stopped vehicle immediately."]),
      B([{ text: "Queue-end collision risk. ", bold: true }, "Continuously compares approach speeds against the back of a growing queue and scores time-to-impact risk — earlier, evidence-based variable speed limit and lane-closure decisions."]),
      B([{ text: "Red X compliance intelligence. ", bold: true }, "Predicts and records non-compliant approach behaviour at closed lanes, complementing existing enforcement cameras with leading-indicator data per gantry."]),

      H2("Fit with operations and assurance"),
      B(["Passive overlay in the regional operations centre: advisory alerts on existing CCTV walls, no interface to signals or MIDAS in initial phases."]),
      B(["Runs on the existing motorway camera estate; degraded-mode value — analytics continue on any camera that has power and a feed, independent of the radar estate."]),
      B(["Every alert is explainable and logged: leading-indicator evidence for ORR safety reporting and KSI-reduction commitments."]),

      P([{ text: "Who this is for: ", bold: true }, "regional operations directors, operational technology teams, and road safety leads accountable for smart motorway performance and KSI targets."]),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 4: PILOT ----------
      H1("The 30-day evidence pilot"),
      P(["Designed so the first decision you make requires no operational change, no procurement of hardware, and no safety approval — only footage you already hold."]),

      new Table({
        width: { size: 9360, type: WidthType.DXA },
        columnWidths: [1560, 4680, 3120],
        rows: [
          new TableRow({
            tableHeader: true,
            children: ["Phase", "Activity", "Output"].map(t => new TableCell({
              width: { size: t === "Activity" ? 4680 : (t === "Phase" ? 1560 : 3120), type: WidthType.DXA },
              shading: { type: ShadingType.CLEAR, fill: ACCENT },
              margins: { top: 100, bottom: 100, left: 140, right: 140 },
              children: [new Paragraph({ children: [new TextRun({ text: t, bold: true, color: "FFFFFF" })] })],
            })),
          }),
          ...[
            ["A — Weeks 1–2", "Retrospective analysis of 72+ hours of recorded CCTV from 2–3 candidate sites (crossings or ALR sections). Fully offline.", "Quantified near-miss and risk profile per site, with event-by-event rationale. Decision-grade regardless of next steps."],
            ["B — Weeks 3–4", "Live shadow mode at one site: real-time prediction running alongside existing systems, alerts logged but not actioned.", "Latency, accuracy and false-alert rates measured against your operators' ground truth."],
            ["C — Post-pilot", "Advisory alerting into the control room; multi-site rollout; API feed into existing incident and risk-management systems.", "Deployment plan, per-site pricing, assurance documentation pack."],
          ].map(([a, b, c]) => new TableRow({
            children: [a, b, c].map((t, i) => new TableCell({
              width: { size: [1560, 4680, 3120][i], type: WidthType.DXA },
              margins: { top: 100, bottom: 100, left: 140, right: 140 },
              children: [new Paragraph({ children: [new TextRun({ text: t, size: 19 })] })],
            })),
          })),
        ],
      }),

      H2("What we need from you"),
      B(["A 60–90 minute scoping session with the relevant safety or operations lead."]),
      B(["72+ hours of recorded footage per candidate site, plus basic site context (layout, signal/warning positions)."]),
      B(["A named point of contact for ground-truth review in Phase B."]),

      H2("What you get even if you stop after Phase A"),
      P(["An independent, quantified risk and near-miss report per site — evidence usable in ALCRM reviews, ORR reporting, enhancement business cases and coroner or RAIB processes — produced from footage that today sits unanalysed."]),

      P([{ text: "Contact: [name] · [email] · [phone]", color: MUTED }], { spacing: { before: 240 } }),
      P([{ text: "FutureFrame — prediction on the cameras you already own.", italics: true, color: ACCENT }]),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => { fs.writeFileSync("FutureFrame_Rail_Highways_Proposition.docx", buf); console.log("written"); });
