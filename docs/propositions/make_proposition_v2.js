const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  LevelFormat, PageBreak, convertInchesToTwip,
} = require("docx");
const fs = require("fs");

const INK = "1A1A1A", ACCENT = "8A1F1F", MUTED = "5F5E5A", LIGHT = "FBEAEA", NAVY = "0C447C";

const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 140 }, children: [new TextRun({ text: t, color: ACCENT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 220, after: 100 }, children: [new TextRun({ text: t, color: INK })] });
const P = (runs, opts = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, ...opts, children: runs.map(r => typeof r === "string" ? new TextRun({ text: r }) : new TextRun(r)) });
const B = (runs) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80, line: 264 }, children: runs.map(r => typeof r === "string" ? new TextRun({ text: r }) : new TextRun(r)) });

const statCell = (num, label, fill = LIGHT, numColor = ACCENT) => new TableCell({
  width: { size: 3120, type: WidthType.DXA },
  shading: { type: ShadingType.CLEAR, fill },
  margins: { top: 140, bottom: 140, left: 160, right: 160 },
  borders: noBorders(),
  children: [
    new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: num, bold: true, size: 30, color: numColor })] }),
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
      // ---------- PAGE 1 ----------
      new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "FUTUREFRAME", bold: true, size: 40, color: ACCENT })] }),
      new Paragraph({ spacing: { after: 260 }, children: [new TextRun({ text: "Accident prediction for rail and strategic roads \u2014 the seconds before impact", size: 26, color: MUTED })] }),

      P([{ text: "Every collision is preceded by a window \u2014 typically two to ten seconds \u2014 in which the physics has already been decided but the impact has not yet happened. A car closing on a queue tail too fast to stop. A vehicle grounded on a level crossing with a train approaching. A person committed to crossing as the barriers fall. Today's cameras record those seconds. FutureFrame ", size: 22 }, { text: "acts in them", bold: true, size: 22 }, { text: ": it watches existing CCTV feeds, computes a live collision probability and a time-to-impact countdown for every developing conflict, and raises the alarm while intervention is still possible.", size: 22 }]),

      H2("What an alert looks like"),
      P([{ text: "COLLISION PREDICTED \u2014 4.8 s to impact \u2014 confidence 91%. Vehicle stationary in lane 2; approaching HGV closing at 54 mph, no lane-change initiated, braking distance exceeded in 1.9 s.", italics: true, color: ACCENT }], { spacing: { after: 60 } }),
      P([{ text: "Every alert carries the countdown, the confidence, and the plain-English physics behind it \u2014 auditable in real time by an operator and after the fact by an investigator.", size: 20, color: MUTED }]),

      H2("Why prediction, not detection"),
      B([{ text: "Detection systems report the hazard. ", bold: true }, "Radar flags the vehicle after it has stopped; obstacle detection reports the obstruction that already exists. The collision that follows is the undetected part."]),
      B([{ text: "Prediction buys the only resource that matters: time. ", bold: true }, "Four seconds of warning is enough to set a signal to danger, trigger a Red X, sound a warning, or drop a speed limit. Zero seconds is a report."]),
      B([{ text: "It runs on infrastructure you already own. ", bold: true }, "A software layer over existing CCTV \u2014 no new trackside or roadside hardware, and in its first phases no connection to signalling or control systems."]),

      H2("Proof you can hold in your hands"),
      P(["Your archives already contain footage of real collisions and near misses. Phase one of our pilot replays the engine over that footage and answers one question per incident: ", { text: "how many seconds of warning existed before impact, and would FutureFrame have raised it?", bold: true }, " No live deployment, no operational risk \u2014 just a verdict on whether your recorded accidents were predictable."]),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 2: RAIL ----------
      H1("Rail: predicting the collision at the boundary"),

      P(["Mainline train separation is the job of signalling and train protection, and FutureFrame does not touch it. The collisions it predicts are the ones signalling cannot see coming: ", { text: "a train and something that should not be in its path", bold: true }, " \u2014 a road vehicle stuck on a crossing, a person committed to crossing, an incursion into a possession or depot movement. These are precisely the accident classes rising today."]),

      statRow([
        statCell("8", "accidental pedestrian deaths at level crossings in 2025\u201326 \u2014 an 11-year high"),
        statCell("457 of 467", "level crossing near misses with trains involved pedestrians (2024\u201325)"),
        statCell("2\u201310 s", "typical prediction window between committed conflict and impact \u2014 enough to act"),
      ]),

      H2("Collision scenarios predicted", ),
      B([{ text: "Vehicle on the crossing, train approaching. ", bold: true }, "A car grounded, queued back over the crossing, or weaving the barriers is tracked the moment its exit becomes improbable. With train approach timing, FutureFrame issues a collision countdown while there is still time for the signaller to act \u2014 the accident class behind the worst UK crossing disasters."]),
      B([{ text: "Person committed to cross. ", bold: true }, "Approach speed, heading and hesitation patterns give seconds of warning that a user will be on the crossing when the train arrives \u2014 including second-train-coming exposure, the classic fatal pattern."]),
      B([{ text: "Depot, yard and possession incursions. ", bold: true }, "Low-speed movements around staff and plant are camera-visible and predictable: FutureFrame flags converging paths between vehicles, plant and people before contact."]),
      B([{ text: "Platform edge. ", bold: true }, "Descent-precursor behaviour at the platform-train interface, flagged with train approach context."]),

      H2("Where the alert goes"),
      B([{ text: "Phase one \u2014 advisory: ", bold: true }, "alerts to the signaller, crossing operator or control room screen. No interface to signalling; outside signalling approvals entirely."]),
      B([{ text: "Later phases \u2014 by your assurance route: ", bold: true }, "automatic triggering of crossing warnings or integration with existing obstacle-detection interfaces, developed under your safety-case processes with a full per-event evidence trail. Explainable rationale on every alert is built for RAIB and coroner scrutiny."]),

      P([{ text: "Who this is for: ", bold: true }, "route level crossing managers, route safety directors, heads of operational safety, and the national level crossing and trespass programmes."]),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 3: HIGHWAYS ----------
      H1("Strategic roads: the crash predicted before the crash"),

      statRow([
        statCell("Reactive", "radar SVD alerts only after a vehicle has already stopped \u2014 the strike that follows is unpredicted"),
        statCell("3\u00D7", "higher risk of death or serious injury when a breakdown occurs in a live lane without a hard shoulder"),
        statCell("2\u201310 s", "typical warning window FutureFrame provides ahead of a predicted impact"),
      ]),

      H2("Collision scenarios predicted"),
      B([{ text: "The secondary strike. ", bold: true }, "The deadliest sequence on all-lane-running roads: a vehicle stops, and an approaching driver fails to react. FutureFrame tracks every vehicle bearing down on a stationary one and predicts the strike \u2014 closing speed, lane-change status, braking margin \u2014 seconds before impact, for each approaching vehicle in turn."]),
      B([{ text: "Queue-end impact. ", bold: true }, "Approach speed against a growing queue tail, scored per vehicle as a time-to-impact countdown \u2014 the evidence basis for earlier variable speed limits and lane closures, and an immediate operator alarm for the vehicle that is not slowing."]),
      B([{ text: "The stop before it happens. ", bold: true }, "Deceleration signature, lane drift and hazard behaviour predict a live-lane stop before the vehicle is stationary \u2014 independent, camera-based cross-cover for radar SVD, on the analytics approach already trialled successfully on the network."]),
      B([{ text: "People on the carriageway. ", bold: true }, "Door-opening and pedestrian-emergence prediction at a stricken vehicle \u2014 the highest-severity exposure \u2014 flagged the moment it becomes likely, with the nearest approaching-vehicle countdown attached."]),

      H2("Where the alert goes"),
      B([{ text: "Phase one \u2014 advisory: ", bold: true }, "collision countdowns on the regional operations centre wall alongside existing feeds; operators act through existing tools (signals, Red X, patrol dispatch). No control-system integration."]),
      B([{ text: "Later phases: ", bold: true }, "machine-to-machine triggering of signs and signals under your assurance processes; per-event explainable logs feed ORR safety reporting and KSI-reduction evidence."]),

      P([{ text: "Who this is for: ", bold: true }, "regional operations directors, operational technology teams, and road safety leads accountable for smart motorway performance and KSI targets."]),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------- PAGE 4: PILOT ----------
      H1("The 30-day \u201Cpredictable accident\u201D pilot"),
      P(["Structured so your first decision needs no live deployment, no new hardware and no safety approval \u2014 only footage you already hold, including footage of incidents that actually happened."]),

      new Table({
        width: { size: 9360, type: WidthType.DXA },
        columnWidths: [1560, 4680, 3120],
        rows: [
          new TableRow({
            tableHeader: true,
            children: ["Phase", "Activity", "Output"].map((t, i) => new TableCell({
              width: { size: [1560, 4680, 3120][i], type: WidthType.DXA },
              shading: { type: ShadingType.CLEAR, fill: ACCENT },
              margins: { top: 100, bottom: 100, left: 140, right: 140 },
              children: [new Paragraph({ children: [new TextRun({ text: t, bold: true, color: "FFFFFF" })] })],
            })),
          }),
          ...[
            ["A \u2014 Weeks 1\u20132", "Incident replay: the engine runs over archive footage of 5\u201310 real collisions and near misses from your network, plus 72+ hours of routine footage per candidate site. Fully offline.", "A per-incident verdict: was it predictable, with how many seconds of warning, on what rationale \u2014 plus each site's live-risk profile."],
            ["B \u2014 Weeks 3\u20134", "Live shadow mode at one site or road section: real-time collision countdowns running alongside existing systems, logged but not actioned.", "Measured warning times, accuracy and false-alarm rates against operator ground truth."],
            ["C \u2014 Post-pilot", "Advisory alerting into the control room; multi-site rollout; integration path into existing systems under your assurance route.", "Deployment plan, per-site pricing, assurance documentation pack."],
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
      B(["A 60\u201390 minute scoping session with the relevant safety or operations lead."]),
      B(["Archive footage of a handful of known incidents, 72+ hours of routine footage per candidate site, and basic site context."]),
      B(["A named contact for ground-truth review in Phase B."]),

      H2("The question the pilot answers"),
      P([{ text: "Of the accidents you have already had on camera, how many were predictable \u2014 and with how many seconds to act? ", bold: true }, "If the answer is what we expect, you will have the evidence to deploy. If it is not, you will have lost thirty days and no operational exposure whatsoever."]),

      P([{ text: "Privacy by design: trajectory-level analysis only \u2014 no facial recognition, no number-plate reading, no biometric retention.", size: 19, color: MUTED }]),

      P([{ text: "Contact: [name] \u00B7 [email] \u00B7 [phone]", color: MUTED }], { spacing: { before: 200 } }),
      P([{ text: "FutureFrame \u2014 the seconds before impact, on the cameras you already own.", italics: true, color: ACCENT }]),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => { fs.writeFileSync("FutureFrame_Accident_Prediction_Proposition.docx", buf); console.log("written"); });
