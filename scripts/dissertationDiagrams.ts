import type { jsPDF } from 'jspdf';
import type {
  FairnessAuditResult,
  FeatureImportance,
  ModelEvaluation,
  ModelId,
  TradeoffPoint,
} from '../src/ml/types.ts';

export function sanitizeText(input: string): string {
  return input
    .replace(/₹/g, 'Rs. ')
    .replace(/→/g, '->')
    .replace(/←/g, '<-')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/≠/g, '!=')
    .replace(/×/g, 'x')
    .replace(/÷/g, '/')
    .replace(/±/g, '+/-')
    .replace(/—/g, '--')
    .replace(/–/g, '-')
    .replace(/−/g, '-')
    .replace(/[“”]/g, '"')
    .replace(/[‘’]/g, "'")
    .replace(/·/g, '|')
    .replace(/•/g, '-')
    .replace(/χ²/g, 'Chi-Square')
    .replace(/χ/g, 'Chi')
    .replace(/Δ/g, 'Delta ')
    .replace(/τ/g, 'tau')
    .replace(/λ/g, 'lambda')
    .replace(/η/g, 'eta')
    .replace(/α/g, 'alpha')
    .replace(/√/g, 'sqrt')
    .replace(/⌈/g, 'ceil(')
    .replace(/⌉/g, ')')
    .replace(/∧/g, 'AND')
    .replace(/∈/g, 'in')
    .replace(/Ŷ/g, 'Y_hat')
    .replace(/[^\x09\x0A\x0D\x20-\x7E]/g, ' ');
}

function drawArrowDown(doc: jsPDF, x: number, y1: number, y2: number) {
  doc.setDrawColor(51, 65, 85);
  doc.setFillColor(51, 65, 85);
  doc.setLineWidth(0.4);
  doc.line(x, y1, x, y2 - 1.8);
  doc.triangle(x, y2, x - 1.3, y2 - 2.3, x + 1.3, y2 - 2.3, 'F');
}

function drawArrowRight(doc: jsPDF, x1: number, x2: number, y: number) {
  doc.setDrawColor(51, 65, 85);
  doc.setFillColor(51, 65, 85);
  doc.setLineWidth(0.4);
  doc.line(x1, y, x2 - 1.8, y);
  doc.triangle(x2, y, x2 - 2.3, y - 1.2, x2 - 2.3, y + 1.2, 'F');
}

/**
 * Figure 3.1: Research Design & Experimental Workflow (Vertical Flowchart matching Govind p. 27)
 */
export function drawResearchDesignFlowchart(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 112;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const steps = [
    {
      title: '1. Problem Formulation & Regulatory Baseline',
      sub: 'Define retail lending bias scope under EEOC Four-Fifths (80%) Rule & RBI FREE-AI',
      fill: [30, 58, 138] as [number, number, number],
      txt: [255, 255, 255] as [number, number, number],
    },
    {
      title: '2. Deterministic Dataset Generation & CSV Ingestion',
      sub: '614-record Indian retail loan corpus (16 attributes, amortized EMI & DTI) + custom CSV parser',
      fill: [239, 246, 255] as [number, number, number],
      txt: [30, 41, 59] as [number, number, number],
    },
    {
      title: '3. Stratified 80:20 Split & Multi-Classifier Training',
      sub: 'Seeded Mulberry32 split (492 Train / 122 Test) -> L2 Logistic Regression, CART, 21-Tree Random Forest',
      fill: [239, 246, 255] as [number, number, number],
      txt: [30, 41, 59] as [number, number, number],
    },
    {
      title: '4. Multi-Attribute Quantitative Bias Auditing',
      sub: 'Compute DI, SPD, EOD, AOD, PPD & 1-df Chi-Square p-value across Gender, Area, Marital Status, Age',
      fill: [254, 243, 199] as [number, number, number],
      txt: [120, 53, 15] as [number, number, number],
    },
    {
      title: '5. Pre-Processing & Zero-Leakage Post-Processing Mitigation',
      sub: 'Compare Unawareness, Kamiran-Calders Reweighing & Train-Calibrated Group Threshold Optimization',
      fill: [236, 253, 245] as [number, number, number],
      txt: [6, 78, 59] as [number, number, number],
    },
    {
      title: '6. Individual Counterfactual Flip Testing & Empirical Evaluation',
      sub: 'Verify decision invariance on constant-merit profiles, ROC-AUC retention & Accuracy-Fairness frontier',
      fill: [30, 58, 138] as [number, number, number],
      txt: [255, 255, 255] as [number, number, number],
    },
  ];

  const boxW = w - 16;
  const boxX = x + 8;
  const boxH = 13.5;
  const gap = 4.2;
  let curY = y + 5;

  steps.forEach((step, idx) => {
    doc.setFillColor(...step.fill);
    doc.setDrawColor(100, 116, 139);
    doc.setLineWidth(0.3);
    doc.roundedRect(boxX, curY, boxW, boxH, 1.8, 1.8, 'FD');

    doc.setTextColor(...step.txt);
    doc.setFont('times', 'bold');
    doc.setFontSize(9.5);
    doc.text(sanitizeText(step.title), x + w / 2, curY + 5.2, { align: 'center' });

    doc.setFont('times', 'normal');
    doc.setFontSize(8);
    doc.text(sanitizeText(step.sub), x + w / 2, curY + 10.3, { align: 'center' });

    if (idx < steps.length - 1) {
      drawArrowDown(doc, x + w / 2, curY + boxH, curY + boxH + gap);
    }
    curY += boxH + gap;
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.1: Development Environment & Toolchain Hub (3x3 Hub matching Govind p. 37)
 */
export function drawToolchainHubDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 74;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const cx = x + w / 2;
  const cy = y + h / 2;
  const hubW = 46;
  const hubH = 18;

  const nodes = [
    { label: 'React 19 + TypeScript', sub: 'Modular UI & Type Safety', gx: -1, gy: -1 },
    { label: 'Vite 8 Build Engine', sub: 'Fast ESM Bundling', gx: 0, gy: -1 },
    { label: 'Tailwind CSS v4', sub: 'Responsive Layout Styling', gx: 1, gy: -1 },
    { label: 'Pure TS ML Core', sub: 'LR, CART & Random Forest', gx: -1, gy: 0 },
    { label: 'Fairness Math Engine', sub: 'DI, SPD, EOD, Chi-Square', gx: 1, gy: 0 },
    { label: 'Recharts Visualization', sub: 'Interactive ROC & Bar Charts', gx: -1, gy: 1 },
    { label: 'Mulberry32 PRNG', sub: 'Deterministic Research Seeds', gx: 0, gy: 1 },
    { label: 'Zero-Backend Runtime', sub: '100% Client-Side Privacy', gx: 1, gy: 1 },
  ];

  const colOffset = 52;
  const rowOffset = 23;
  const nodeW = 44;
  const nodeH = 14;

  // Draw connectors first
  doc.setDrawColor(148, 163, 184);
  doc.setLineWidth(0.35);
  nodes.forEach((n) => {
    const nx = cx + n.gx * colOffset;
    const ny = cy + n.gy * rowOffset;
    doc.line(cx, cy, nx, ny);
  });

  // Draw peripheral nodes
  nodes.forEach((n) => {
    const nx = cx + n.gx * colOffset - nodeW / 2;
    const ny = cy + n.gy * rowOffset - nodeH / 2;
    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(71, 85, 105);
    doc.setLineWidth(0.3);
    doc.roundedRect(nx, ny, nodeW, nodeH, 1.5, 1.5, 'FD');

    doc.setTextColor(15, 23, 42);
    doc.setFont('times', 'bold');
    doc.setFontSize(8.5);
    doc.text(sanitizeText(n.label), nx + nodeW / 2, ny + 5.6, { align: 'center' });
    doc.setFont('times', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(71, 85, 105);
    doc.text(sanitizeText(n.sub), nx + nodeW / 2, ny + 10.6, { align: 'center' });
  });

  // Draw Center Hub
  doc.setFillColor(30, 58, 138);
  doc.setDrawColor(15, 23, 42);
  doc.setLineWidth(0.5);
  doc.roundedRect(cx - hubW / 2, cy - hubH / 2, hubW, hubH, 2.5, 2.5, 'FD');
  doc.setTextColor(255, 255, 255);
  doc.setFont('times', 'bold');
  doc.setFontSize(10);
  doc.text('FairLend Research', cx, cy - 1.2, { align: 'center' });
  doc.setFont('times', 'normal');
  doc.setFontSize(7.8);
  doc.text('Application Architecture', cx, cy + 4.4, { align: 'center' });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.2: FairLend 4-Workspace End-User Workflow Diagram
 */
export function drawWorkspaceArchitectureDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 62;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  // Top Header Bar
  doc.setFillColor(15, 23, 42);
  doc.roundedRect(x + 8, y + 5, w - 16, 11, 1.5, 1.5, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('times', 'bold');
  doc.setFontSize(9.5);
  doc.text('FairLend Research Web Workspace (Client-Side Single-Page Application)', x + w / 2, y + 11.8, {
    align: 'center',
  });

  const workspaces = [
    {
      num: '1. Loan Predictor',
      tag: 'Default Landing View',
      items: ['Applicant Sliders & EMI', 'Baseline vs. Fair Decision', 'Local Factor Attribution', 'Counterfactual Flip Test'],
      accent: [30, 64, 175] as [number, number, number],
    },
    {
      num: '2. Bias Audit',
      tag: 'Fairness Diagnostics',
      items: ['Attribute & Model Picker', 'Subgroup Approval Chart', '4 Mitigation Controls', 'All-4-Trait Parity Table'],
      accent: [180, 83, 9] as [number, number, number],
    },
    {
      num: '3. Model Lab',
      tag: 'Classifier Benchmark',
      items: ['LR vs. CART vs. RF Table', 'Accuracy, F1 & ROC-AUC', 'Multi-Model ROC Curve', 'Top Feature Drivers Bar'],
      accent: [4, 120, 87] as [number, number, number],
    },
    {
      num: '4. Dataset & CSV',
      tag: 'Data Management',
      items: ['614-Row Records Table', 'Search & Trait Filtering', 'Custom CSV Ingestion', 'Sample CSV Export'],
      accent: [109, 40, 217] as [number, number, number],
    },
  ];

  const cardGap = 3.5;
  const cardW = (w - 16 - cardGap * 3) / 4;
  const cardY = y + 23;
  const cardH = 34;

  workspaces.forEach((ws, i) => {
    const cx = x + 8 + i * (cardW + cardGap);
    drawArrowDown(doc, cx + cardW / 2, y + 16, cardY);

    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.3);
    doc.roundedRect(cx, cardY, cardW, cardH, 1.5, 1.5, 'FD');

    doc.setFillColor(...ws.accent);
    doc.rect(cx, cardY, cardW, 7.5, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('times', 'bold');
    doc.setFontSize(8.2);
    doc.text(ws.num, cx + cardW / 2, cardY + 5, { align: 'center' });

    doc.setTextColor(71, 85, 105);
    doc.setFont('times', 'italic');
    doc.setFontSize(7.2);
    doc.text(ws.tag, cx + cardW / 2, cardY + 11.8, { align: 'center' });

    doc.setTextColor(30, 41, 59);
    doc.setFont('times', 'normal');
    doc.setFontSize(7.3);
    ws.items.forEach((item, j) => {
      doc.text('- ' + item, cx + 2.2, cardY + 17 + j * 4.3);
    });
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.3: On-Device ML Training, Bias Auditing & Counterfactual Pipeline
 */
export function drawMlPipelineDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 44;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const stages = [
    { t: 'Stage 1', h: 'Ingestion & EMI/DTI', b: '614 rows / CSV\n9.2% p.a. EMI\nZ-score scaling' },
    { t: 'Stage 2', h: 'Stratified Split', b: 'Mulberry32 seed\n492 Train (80%)\n122 Test (20%)' },
    { t: 'Stage 3', h: 'Model Training', b: 'L2 Logistic Reg.\nWeighted CART\n21-Tree Forest' },
    { t: 'Stage 4', h: 'Fairness Engine', b: 'Reweighing W(A,Y)\nTrain Thresholds\nDI / SPD / EOD' },
    { t: 'Stage 5', h: 'Live Inference', b: 'Baseline vs. Fair\nLocal Attribution\n4-Trait Flips' },
  ];

  const gap = 4.5;
  const boxW = (w - 12 - gap * 4) / 5;
  const boxH = 30;
  const by = y + 7;

  stages.forEach((s, i) => {
    const bx = x + 6 + i * (boxW + gap);
    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(51, 65, 85);
    doc.setLineWidth(0.35);
    doc.roundedRect(bx, by, boxW, boxH, 1.5, 1.5, 'FD');

    doc.setFillColor(30, 58, 138);
    doc.rect(bx, by, boxW, 6.2, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('times', 'bold');
    doc.setFontSize(7.6);
    doc.text(s.t, bx + boxW / 2, by + 4.3, { align: 'center' });

    doc.setTextColor(15, 23, 42);
    doc.setFont('times', 'bold');
    doc.setFontSize(7.8);
    doc.text(s.h, bx + boxW / 2, by + 11.2, { align: 'center' });

    doc.setFont('times', 'normal');
    doc.setFontSize(7.2);
    doc.setTextColor(51, 65, 85);
    s.b.split('\n').forEach((line, li) => {
      doc.text(line, bx + boxW / 2, by + 16.5 + li * 4.3, { align: 'center' });
    });

    if (i < stages.length - 1) {
      drawArrowRight(doc, bx + boxW, bx + boxW + gap, by + boxH / 2);
    }
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.4: Five-Branch Fairness Metrics & Mitigation Taxonomy (matching Govind p. 39)
 */
export function drawFairnessTaxonomyDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 68;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const rootW = 72;
  const rootH = 11;
  const rootX = x + (w - rootW) / 2;
  const rootY = y + 5;

  doc.setFillColor(30, 58, 138);
  doc.roundedRect(rootX, rootY, rootW, rootH, 2, 2, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('times', 'bold');
  doc.setFontSize(9.5);
  doc.text('FairLend Fairness & Mitigation Taxonomy', x + w / 2, rootY + 7, { align: 'center' });

  const branches = [
    {
      title: 'Group Parity',
      lines: ['Disparate Impact', '(EEOC >= 0.80)', 'Statistical Parity', 'Diff (|SPD|<=0.10)'],
      c: [37, 99, 235] as [number, number, number],
    },
    {
      title: 'Error Parity',
      lines: ['Equal Opportunity', 'Diff (TPR gap)', 'Average Odds', 'Predictive Parity'],
      c: [13, 148, 136] as [number, number, number],
    },
    {
      title: 'Stat. Inference',
      lines: ['2x2 Contingency', 'Pearson Chi-Sq.', 'Exact 1-df erfc', 'p < 0.05 Testing'],
      c: [180, 83, 9] as [number, number, number],
    },
    {
      title: 'Pre-Processing',
      lines: ['Unawareness', '(Drop Protected)', 'Kamiran-Calders', 'Reweighing W(A,Y)'],
      c: [124, 58, 237] as [number, number, number],
    },
    {
      title: 'Post-Processing',
      lines: ['Group Threshold', 'Grid Search (Train)', 'Counterfactual', '4-Trait Flip Check'],
      c: [190, 24, 93] as [number, number, number],
    },
  ];

  const gap = 3;
  const bw = (w - 10 - gap * 4) / 5;
  const by = y + 25;
  const bh = 37;
  const busY = y + 20.5;

  doc.setDrawColor(71, 85, 105);
  doc.setLineWidth(0.35);
  doc.line(x + w / 2, rootY + rootH, x + w / 2, busY);
  const firstCx = x + 5 + bw / 2;
  const lastCx = x + 5 + 4 * (bw + gap) + bw / 2;
  doc.line(firstCx, busY, lastCx, busY);

  branches.forEach((b, i) => {
    const bx = x + 5 + i * (bw + gap);
    const bcx = bx + bw / 2;
    drawArrowDown(doc, bcx, busY, by);

    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.3);
    doc.roundedRect(bx, by, bw, bh, 1.5, 1.5, 'FD');

    doc.setFillColor(...b.c);
    doc.rect(bx, by, bw, 7.2, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('times', 'bold');
    doc.setFontSize(8);
    doc.text(b.title, bcx, by + 5, { align: 'center' });

    doc.setTextColor(30, 41, 59);
    doc.setFont('times', 'normal');
    doc.setFontSize(7.4);
    b.lines.forEach((ln, li) => {
      doc.text(ln, bcx, by + 13 + li * 5.6, { align: 'center' });
    });
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.5: Live ROC Curve Comparison (plotted from actual ML evaluations)
 */
export function drawRocCurveChart(
  doc: jsPDF,
  x: number,
  y: number,
  w: number,
  evals: Record<ModelId, ModelEvaluation>
): number {
  const h = 76;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(255, 255, 255);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const plotX = x + 18;
  const plotY = y + 9;
  const plotW = w - 74;
  const plotH = h - 22;

  // Grid lines
  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.2);
  for (let i = 0; i <= 5; i++) {
    const gy = plotY + (plotH * i) / 5;
    const gx = plotX + (plotW * i) / 5;
    doc.line(plotX, gy, plotX + plotW, gy);
    doc.line(gx, plotY, gx, plotY + plotH);

    doc.setFont('times', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(71, 85, 105);
    doc.text((1 - i * 0.2).toFixed(1), plotX - 2, gy + 1.2, { align: 'right' });
    doc.text((i * 0.2).toFixed(1), gx, plotY + plotH + 4.5, { align: 'center' });
  }

  // Axes
  doc.setDrawColor(51, 65, 85);
  doc.setLineWidth(0.4);
  doc.line(plotX, plotY, plotX, plotY + plotH);
  doc.line(plotX, plotY + plotH, plotX + plotW, plotY + plotH);

  // Axis Labels
  doc.setFont('times', 'bold');
  doc.setFontSize(8.5);
  doc.setTextColor(15, 23, 42);
  doc.text('False Positive Rate (FPR)', plotX + plotW / 2, plotY + plotH + 10.5, { align: 'center' });
  doc.text('TPR', plotX - 12.5, plotY + plotH / 2, { align: 'center' });

  // Diagonal random baseline
  doc.setDrawColor(148, 163, 184);
  doc.setLineWidth(0.3);
  for (let s = 0; s < 20; s += 2) {
    const x1 = plotX + (plotW * s) / 20;
    const y1 = plotY + plotH - (plotH * s) / 20;
    const x2 = plotX + (plotW * (s + 1)) / 20;
    const y2 = plotY + plotH - (plotH * (s + 1)) / 20;
    doc.line(x1, y1, x2, y2);
  }

  const series: { id: ModelId; name: string; color: [number, number, number] }[] = [
    { id: 'logistic_regression', name: 'Logistic Regression', color: [37, 99, 235] },
    { id: 'random_forest', name: 'Random Forest', color: [5, 150, 105] },
    { id: 'decision_tree', name: 'Decision Tree', color: [217, 119, 6] },
  ];

  series.forEach((s) => {
    const pts = evals[s.id].rocCurve;
    doc.setDrawColor(...s.color);
    doc.setLineWidth(0.75);
    for (let i = 1; i < pts.length; i++) {
      const px1 = plotX + pts[i - 1].fpr * plotW;
      const py1 = plotY + plotH - pts[i - 1].tpr * plotH;
      const px2 = plotX + pts[i].fpr * plotW;
      const py2 = plotY + plotH - pts[i].tpr * plotH;
      doc.line(px1, py1, px2, py2);
    }
  });

  // Legend box on right
  const legX = plotX + plotW + 5;
  const legY = plotY + 6;
  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.25);
  doc.roundedRect(legX, legY, 47, 36, 1.5, 1.5, 'FD');

  doc.setFont('times', 'bold');
  doc.setFontSize(8.2);
  doc.setTextColor(15, 23, 42);
  doc.text('Classifier (ROC-AUC)', legX + 3, legY + 6);

  series.forEach((s, idx) => {
    const ly = legY + 12.5 + idx * 7;
    doc.setDrawColor(...s.color);
    doc.setLineWidth(1.1);
    doc.line(legX + 3, ly - 1, legX + 9, ly - 1);
    doc.setFont('times', 'normal');
    doc.setFontSize(7.6);
    doc.setTextColor(30, 41, 59);
    doc.text(`${s.name.split(' ')[0]} (${evals[s.id].rocAuc.toFixed(3)})`, legX + 11, ly);
  });

  const lyRand = legY + 33;
  doc.setDrawColor(148, 163, 184);
  doc.setLineWidth(0.5);
  doc.line(legX + 3, lyRand - 1, legX + 9, lyRand - 1);
  doc.setFontSize(7.4);
  doc.setTextColor(100, 116, 139);
  doc.text('Random (0.500)', legX + 11, lyRand);

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.6: Horizontal Bar Chart of Top Predictive & Protected Feature Importances
 */
export function drawFeatureImportanceChart(
  doc: jsPDF,
  x: number,
  y: number,
  w: number,
  features: FeatureImportance[]
): number {
  const top = features.slice(0, 8);
  const h = 72;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(255, 255, 255);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const labelW = 54;
  const barAreaW = w - labelW - 22;
  const maxImp = Math.max(...top.map((f) => f.importance), 0.25);

  // Legend
  doc.setFillColor(37, 99, 235);
  doc.rect(x + labelW, y + 4.5, 4, 3, 'F');
  doc.setFont('times', 'normal');
  doc.setFontSize(7.6);
  doc.setTextColor(30, 41, 59);
  doc.text('Financial / Merit Feature', x + labelW + 5.5, y + 7);

  doc.setFillColor(220, 38, 38);
  doc.rect(x + labelW + 46, y + 4.5, 4, 3, 'F');
  doc.text('Protected Demographic Attribute', x + labelW + 51.5, y + 7);

  let curY = y + 12.5;
  const rowH = 7;

  top.forEach((f) => {
    doc.setFont('times', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(15, 23, 42);
    const shortLabel = sanitizeText(f.label).replace(' (Protected)', ' [Prot.]');
    doc.text(shortLabel, x + labelW - 2, curY + 3.6, { align: 'right' });

    const bw = Math.max(1.5, (f.importance / maxImp) * barAreaW);
    if (f.isProtected) {
      doc.setFillColor(220, 38, 38);
    } else {
      doc.setFillColor(37, 99, 235);
    }
    doc.roundedRect(x + labelW, curY + 0.6, bw, 4.2, 0.8, 0.8, 'F');

    doc.setFont('times', 'bold');
    doc.setFontSize(7.5);
    doc.setTextColor(51, 65, 85);
    doc.text(`${(f.importance * 100).toFixed(1)}%`, x + labelW + bw + 2, curY + 3.7);
    curY += rowH;
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.7: Grouped Bar Chart — Subgroup Approval Rates (Baseline vs. Mitigated across all 4 traits)
 */
export function drawSubgroupApprovalChart(
  doc: jsPDF,
  x: number,
  y: number,
  w: number,
  baseAudits: Record<string, FairnessAuditResult>,
  mitAudits: Record<string, FairnessAuditResult>
): number {
  const h = 72;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(255, 255, 255);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const plotX = x + 16;
  const plotY = y + 13;
  const plotW = w - 24;
  const plotH = h - 28;

  // Legend
  doc.setFillColor(30, 58, 138);
  doc.rect(plotX, y + 4.5, 4, 3, 'F');
  doc.setFont('times', 'normal');
  doc.setFontSize(7.8);
  doc.setTextColor(30, 41, 59);
  doc.text('Privileged Group (Baseline)', plotX + 5.5, y + 7);

  doc.setFillColor(220, 38, 38);
  doc.rect(plotX + 48, y + 4.5, 4, 3, 'F');
  doc.text('Unprivileged (Baseline)', plotX + 53.5, y + 7);

  doc.setFillColor(5, 150, 105);
  doc.rect(plotX + 92, y + 4.5, 4, 3, 'F');
  doc.text('Unprivileged (Mitigated)', plotX + 97.5, y + 7);

  // Horizontal grid
  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.2);
  for (let i = 0; i <= 4; i++) {
    const gy = plotY + (plotH * i) / 4;
    doc.line(plotX, gy, plotX + plotW, gy);
    doc.setFontSize(7.4);
    doc.setTextColor(71, 85, 105);
    doc.text(`${100 - i * 25}%`, plotX - 2, gy + 1.2, { align: 'right' });
  }

  // Axes
  doc.setDrawColor(51, 65, 85);
  doc.setLineWidth(0.4);
  doc.line(plotX, plotY, plotX, plotY + plotH);
  doc.line(plotX, plotY + plotH, plotX + plotW, plotY + plotH);

  const attrs = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const groupW = plotW / attrs.length;
  const barW = 7.5;

  attrs.forEach((attr, idx) => {
    const ba = baseAudits[attr];
    const ma = mitAudits[attr];
    const gx = plotX + idx * groupW + groupW / 2;

    const vals = [
      { v: ba.privilegedRate, c: [30, 58, 138] as [number, number, number], dx: -barW * 1.6 },
      { v: ba.unprivilegedRate, c: [220, 38, 38] as [number, number, number], dx: -barW * 0.5 },
      { v: ma.unprivilegedRate, c: [5, 150, 105] as [number, number, number], dx: barW * 0.6 },
    ];

    vals.forEach((item) => {
      const bh = Math.max(1, item.v * plotH);
      const bx = gx + item.dx;
      const by = plotY + plotH - bh;
      doc.setFillColor(...item.c);
      doc.rect(bx, by, barW, bh, 'F');

      doc.setFont('times', 'normal');
      doc.setFontSize(6.6);
      doc.setTextColor(30, 41, 59);
      doc.text(`${(item.v * 100).toFixed(0)}%`, bx + barW / 2, by - 1.2, { align: 'center' });
    });

    doc.setFont('times', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(15, 23, 42);
    doc.text(sanitizeText(ba.attributeLabel), gx, plotY + plotH + 5.5, { align: 'center' });
    doc.setFont('times', 'normal');
    doc.setFontSize(6.8);
    doc.setTextColor(71, 85, 105);
    doc.text(`DI: ${ba.disparateImpact.toFixed(2)} -> ${ma.disparateImpact.toFixed(2)}`, gx, plotY + plotH + 9.5, {
      align: 'center',
    });
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 4.8: Accuracy-Fairness Pareto Trade-Off Curve
 */
export function drawTradeoffCurveChart(
  doc: jsPDF,
  x: number,
  y: number,
  w: number,
  points: TradeoffPoint[]
): number {
  const h = 72;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(255, 255, 255);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const plotX = x + 18;
  const plotY = y + 12;
  const plotW = w - 36;
  const plotH = h - 26;

  // Legend
  doc.setDrawColor(37, 99, 235);
  doc.setLineWidth(0.9);
  doc.line(plotX, y + 6, plotX + 7, y + 6);
  doc.setFont('times', 'normal');
  doc.setFontSize(7.8);
  doc.setTextColor(30, 41, 59);
  doc.text('Accuracy (%) [Left Axis]', plotX + 9, y + 7);

  doc.setDrawColor(5, 150, 105);
  doc.line(plotX + 55, y + 6, plotX + 62, y + 6);
  doc.text('Disparate Impact Ratio [Right Axis]', plotX + 64, y + 7);

  // Horizontal grid
  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.2);
  for (let i = 0; i <= 4; i++) {
    const gy = plotY + (plotH * i) / 4;
    doc.line(plotX, gy, plotX + plotW, gy);

    // Left axis: 60% to 100%
    const accTick = 100 - i * 10;
    doc.setFontSize(7.3);
    doc.setTextColor(37, 99, 235);
    doc.text(`${accTick}%`, plotX - 2, gy + 1.2, { align: 'right' });

    // Right axis: 0.50 to 1.30
    const diTick = 1.3 - i * 0.2;
    doc.setTextColor(5, 150, 105);
    doc.text(diTick.toFixed(2), plotX + plotW + 2, gy + 1.2, { align: 'left' });
  }

  // EEOC 0.80 horizontal guide line
  const eeocY = plotY + ((1.3 - 0.8) / 0.8) * plotH;
  doc.setDrawColor(217, 119, 6);
  doc.setLineWidth(0.35);
  for (let s = 0; s < plotW; s += 4) {
    doc.line(plotX + s, eeocY, Math.min(plotX + plotW, plotX + s + 2), eeocY);
  }
  doc.setFontSize(6.8);
  doc.setTextColor(180, 83, 9);
  doc.text('EEOC 0.80 Threshold', plotX + plotW - 2, eeocY - 1.2, { align: 'right' });

  // Axes
  doc.setDrawColor(51, 65, 85);
  doc.setLineWidth(0.4);
  doc.line(plotX, plotY, plotX, plotY + plotH);
  doc.line(plotX + plotW, plotY, plotX + plotW, plotY + plotH);
  doc.line(plotX, plotY + plotH, plotX + plotW, plotY + plotH);

  const n = Math.max(1, points.length - 1);
  const accCoords = points.map((p, i) => ({
    px: plotX + (i / n) * plotW,
    py: plotY + Math.max(0, Math.min(1, (100 - p.accuracy) / 40)) * plotH,
    p,
  }));
  const diCoords = points.map((p, i) => ({
    px: plotX + (i / n) * plotW,
    py: plotY + Math.max(0, Math.min(1, (1.3 - p.disparateImpact) / 0.8)) * plotH,
    p,
  }));

  // Draw Accuracy line
  doc.setDrawColor(37, 99, 235);
  doc.setFillColor(37, 99, 235);
  doc.setLineWidth(0.75);
  for (let i = 1; i < accCoords.length; i++) {
    doc.line(accCoords[i - 1].px, accCoords[i - 1].py, accCoords[i].px, accCoords[i].py);
  }
  accCoords.forEach((c) => {
    doc.circle(c.px, c.py, 1, 'F');
    doc.setFontSize(7);
    doc.setTextColor(51, 65, 85);
    doc.text(c.p.shift.toFixed(2), c.px, plotY + plotH + 4.5, { align: 'center' });
  });

  // Draw DI line
  doc.setDrawColor(5, 150, 105);
  doc.setFillColor(5, 150, 105);
  doc.setLineWidth(0.75);
  for (let i = 1; i < diCoords.length; i++) {
    doc.line(diCoords[i - 1].px, diCoords[i - 1].py, diCoords[i].px, diCoords[i].py);
  }
  diCoords.forEach((c) => {
    doc.circle(c.px, c.py, 1, 'F');
  });

  doc.setFont('times', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(15, 23, 42);
  doc.text('Threshold Calibration Shift (Delta)', plotX + plotW / 2, plotY + plotH + 10, { align: 'center' });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 5.1: Objectives -> Key Findings -> Contribution 4-Row Matrix (matching Govind p. 47)
 */
export function drawObjectivesToContributionDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 82;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const colGap = 6;
  const colW = (w - 10 - colGap * 2) / 3;
  const headers = ['Research Objectives', 'Empirical Findings', 'Research Contribution'];
  const headerColors: [number, number, number][] = [
    [30, 58, 138],
    [180, 83, 9],
    [4, 120, 87],
  ];

  headers.forEach((hdr, c) => {
    const cx = x + 5 + c * (colW + colGap);
    doc.setFillColor(...headerColors[c]);
    doc.roundedRect(cx, y + 4.5, colW, 8, 1.2, 1.2, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('times', 'bold');
    doc.setFontSize(8.5);
    doc.text(hdr, cx + colW / 2, y + 9.8, { align: 'center' });
  });

  const rows = [
    [
      'Train & compare interpretable\ncredit classifiers on Indian\nretail loan profiles',
      'L2 Logistic Regression & RF\nachieve >0.84 ROC-AUC with\nCIBIL & Credit History top',
      'Zero-backend TypeScript ML\nbenchmark running fully\nin-browser in <300 ms',
    ],
    [
      'Audit approval disparities\nacross Gender, Property Area,\nMarital Status & Age Group',
      'Baseline models show DI < 0.80\nacross historically biased\nunprivileged cohorts',
      'Unified 5-metric fairness &\n1-df Chi-Square statistical\nverification framework',
    ],
    [
      'Evaluate pre-processing vs.\npost-processing mitigation\nwithout test leakage',
      'Unawareness retains proxy bias;\nReweighing & Threshold Opt.\nrestore DI >= 0.80 safely',
      'Train-calibrated threshold\ngrid search preserving high\naccuracy & ROC-AUC',
    ],
    [
      'Provide individual decision\nexplainability & counterfactual\nattribute-flip auditing',
      'Borderline rural/female cases\nflip under baseline but stay\ninvariant post-mitigation',
      'Interactive Loan Predictor\naligned with RBI FREE-AI\ntransparency mandates',
    ],
  ];

  const rowH = 14.5;
  const rowGap = 2.2;
  let ry = y + 15;

  rows.forEach((row) => {
    row.forEach((cell, c) => {
      const cx = x + 5 + c * (colW + colGap);
      doc.setFillColor(255, 255, 255);
      doc.setDrawColor(148, 163, 184);
      doc.setLineWidth(0.28);
      doc.roundedRect(cx, ry, colW, rowH, 1.2, 1.2, 'FD');

      doc.setTextColor(30, 41, 59);
      doc.setFont('times', 'normal');
      doc.setFontSize(7.2);
      cell.split('\n').forEach((ln, li) => {
        doc.text(ln, cx + colW / 2, ry + 4.3 + li * 3.8, { align: 'center' });
      });

      if (c < 2) {
        drawArrowRight(doc, cx + colW, cx + colW + colGap, ry + rowH / 2);
      }
    });
    ry += rowH + rowGap;
  });

  doc.setTextColor(0, 0, 0);
  return h;
}

/**
 * Figure 5.2: Phased Roadmap for Future Work (Near-Term / Mid-Term / Long-Term matching Govind p. 49)
 */
export function drawFutureRoadmapDiagram(doc: jsPDF, x: number, y: number, w: number): number {
  const h = 58;
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, w, h, 2, 2, 'FD');

  const phases = [
    {
      title: 'Near-Term (0 - 6 Months)',
      color: [37, 99, 235] as [number, number, number],
      bullets: [
        'Add Gradient Boosted Trees',
        'Intersectional Gender x Area',
        'Exportable JSON Audit Logs',
        'Automated Unit Test CI Suite',
      ],
    },
    {
      title: 'Mid-Term (6 - 12 Months)',
      color: [13, 148, 136] as [number, number, number],
      bullets: [
        'Causal Structural DAG Audits',
        'In-Processing Fair Constraints',
        'WebWorker Async Large CSVs',
        'Multi-Language Adverse Notices',
      ],
    },
    {
      title: 'Long-Term (12+ Months)',
      color: [109, 40, 217] as [number, number, number],
      bullets: [
        'Live Bureau & Core Bank APIs',
        'Continuous Drift Monitoring',
        'RBI FREE-AI Compliance Pack',
        'Federated Cross-Lender Audits',
      ],
    },
  ];

  const gap = 6;
  const pw = (w - 10 - gap * 2) / 3;
  const py = y + 8;
  const ph = 42;

  phases.forEach((p, idx) => {
    const px = x + 5 + idx * (pw + gap);
    doc.setFillColor(255, 255, 255);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.32);
    doc.roundedRect(px, py, pw, ph, 1.8, 1.8, 'FD');

    doc.setFillColor(...p.color);
    doc.rect(px, py, pw, 8.5, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('times', 'bold');
    doc.setFontSize(8.5);
    doc.text(p.title, px + pw / 2, py + 5.7, { align: 'center' });

    doc.setTextColor(30, 41, 59);
    doc.setFont('times', 'normal');
    doc.setFontSize(7.8);
    p.bullets.forEach((b, bi) => {
      doc.text('- ' + b, px + 3, py + 15.5 + bi * 6.5);
    });

    if (idx < phases.length - 1) {
      drawArrowRight(doc, px + pw, px + pw + gap, py + ph / 2);
    }
  });

  doc.setTextColor(0, 0, 0);
  return h;
}
