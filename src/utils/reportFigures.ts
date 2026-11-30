import { ModelId, SensitiveAttribute } from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';

export const REPORT_STATIC_IMAGES = {
  coverFairness: {
    src: '/src/assets/images/fig_credit_fairness_cover_1796033514088.jpg',
    figureNo: 'Figure 1.1',
    title: 'Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness',
    alt: 'Balanced metallic scale with cobalt pans flanked by symmetric credit analytics graphs representing fair loan underwriting',
  },
  biasPipeline: {
    src: '/src/assets/images/fig_bias_lifecycle_concept_1796033516880.jpg',
    figureNo: 'Figure 3.2',
    title: 'Pre-Processing and Post-Processing Fairness Calibration Lifecycle',
    alt: 'Isometric glass pipeline filtering unsorted slate data blocks into orderly cobalt and emerald outputs through a calibration prism',
  },
  counterfactualPrism: {
    src: '/src/assets/images/fig_counterfactual_audit_1796033516247.jpg',
    figureNo: 'Figure 4.4',
    title: 'Counterfactual Fairness Invariance Paradigm Across Protected Demographic Flips',
    alt: 'Two mirrored geometric applicant silhouettes evaluated symmetrically across an optical prism with balanced approval beams',
  },
} as const;

export interface EmbeddedReportFigures {
  coverFairness: string | null;
  biasPipeline: string | null;
  counterfactualPrism: string | null;
  architectureDiagram: string;
  rocCurveChart: string;
  subgroupDisparityChart: string;
  tradeoffChart: string;
  featureImportanceChart: string;
}

export async function fetchImageAsDataUri(url: string): Promise<string | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const blob = await res.blob();
    return await new Promise<string | null>((resolve) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(typeof reader.result === 'string' ? reader.result : null);
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(blob);
    });
  } catch {
    return null;
  }
}

function createHiDpiCanvas(width: number, height: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const scale = 2;
  const canvas = document.createElement('canvas');
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d')!;
  ctx.scale(scale, scale);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, width, height);
  return { canvas, ctx };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function renderArchitectureDiagramPng(): string {
  const W = 760;
  const H = 170;
  const { canvas, ctx } = createHiDpiCanvas(W, H);

  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  const boxes = [
    { x: 16, title: '1. Data Ingestion', sub1: '614 Loan Records', sub2: 'or Custom CSV' },
    { x: 164, title: '2. Preprocessing', sub1: 'Z-Score & Log10', sub2: '80:20 Stratified' },
    { x: 312, title: '3. Model Training', sub1: 'LogReg / CART / RF', sub2: 'Sample Reweighing' },
    { x: 460, title: '4. Fairness Audit', sub1: 'DI, SPD, EOD, AOD', sub2: 'Threshold Tuning' },
    { x: 608, title: '5. Explain & Report', sub1: 'Counterfactuals', sub2: 'M.Sc. IT Report' },
  ];

  boxes.forEach((b, idx) => {
    drawRoundedRect(ctx, b.x, 26, 134, 96, 6);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.strokeStyle = idx === 3 ? '#1d4ed8' : '#cbd5e1';
    ctx.lineWidth = idx === 3 ? 2 : 1.2;
    ctx.stroke();

    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 11.5px "Plus Jakarta Sans", Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(b.title, b.x + 67, 56);

    ctx.fillStyle = '#475569';
    ctx.font = '10.5px "DM Sans", Arial, sans-serif';
    ctx.fillText(b.sub1, b.x + 67, 80);

    ctx.fillStyle = '#64748b';
    ctx.fillText(b.sub2, b.x + 67, 98);

    if (idx < boxes.length - 1) {
      const startX = b.x + 134;
      const endX = boxes[idx + 1].x - 3;
      const midY = 74;
      ctx.strokeStyle = '#475569';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(startX, midY);
      ctx.lineTo(endX, midY);
      ctx.stroke();

      ctx.fillStyle = '#475569';
      ctx.beginPath();
      ctx.moveTo(endX + 2, midY);
      ctx.lineTo(endX - 5, midY - 4);
      ctx.lineTo(endX - 5, midY + 4);
      ctx.closePath();
      ctx.fill();
    }
  });

  ctx.fillStyle = '#475569';
  ctx.font = '11px "DM Sans", Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Five-Stage Loan Approval Prediction, Algorithmic Bias Auditing, and Mitigation Pipeline', W / 2, 148);

  return canvas.toDataURL('image/png');
}

export function renderRocCurvePng(experiment: FullExperimentBundle): string {
  const W = 680;
  const H = 340;
  const { canvas, ctx } = createHiDpiCanvas(W, H);

  const padL = 62;
  const padR = 28;
  const padT = 44;
  const padB = 54;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 13px Arial, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('Receiver Operating Characteristic (ROC) — Held-Out Test Set', padL, 26);

  // Grid lines & ticks
  ctx.font = '10.5px monospace';
  for (let i = 0; i <= 5; i++) {
    const val = i / 5;
    const x = padL + val * plotW;
    const y = padT + (1 - val) * plotH;

    ctx.strokeStyle = '#f1f5f9';
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = '#475569';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(1), padL - 8, y + 4);
    ctx.textAlign = 'center';
    ctx.fillText(val.toFixed(1), x, padT + plotH + 16);
  }

  // Axes border
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Diagonal random line
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT);
  ctx.stroke();
  ctx.restore();

  const series: { id: ModelId; label: string; color: string }[] = [
    { id: 'logistic_regression', label: 'Logistic Reg', color: '#1d4ed8' },
    { id: 'random_forest', label: 'Random Forest', color: '#0f766e' },
    { id: 'decision_tree', label: 'Decision Tree', color: '#b45309' },
  ];

  series.forEach((s) => {
    const ev = experiment.modelEvaluations[s.id];
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ev.rocCurve.forEach((pt, idx) => {
      const px = padL + pt.fpr * plotW;
      const py = padT + (1 - pt.tpr) * plotH;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  });

  // Axis labels
  ctx.fillStyle = '#334155';
  ctx.font = '11px Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('False Positive Rate (1 - Specificity)', padL + plotW / 2, H - 14);

  ctx.save();
  ctx.translate(18, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('True Positive Rate (Recall)', 0, 0);
  ctx.restore();

  // Legend box inside bottom-right
  const legX = padL + plotW - 196;
  const legY = padT + plotH - 74;
  ctx.fillStyle = 'rgba(255,255,255,0.95)';
  ctx.fillRect(legX, legY, 186, 66);
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(legX, legY, 186, 66);

  series.forEach((s, i) => {
    const ev = experiment.modelEvaluations[s.id];
    const rowY = legY + 18 + i * 19;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(legX + 10, rowY - 3);
    ctx.lineTo(legX + 26, rowY - 3);
    ctx.stroke();

    ctx.fillStyle = '#1e293b';
    ctx.font = '10.5px monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`${s.label} (${ev.rocAuc.toFixed(3)})`, legX + 34, rowY);
  });

  return canvas.toDataURL('image/png');
}

export function renderSubgroupDisparityPng(
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute
): string {
  const W = 680;
  const H = 340;
  const { canvas, ctx } = createHiDpiCanvas(W, H);

  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const attrLabel = ATTRIBUTE_META[activeAttribute].label;

  const padL = 62;
  const padR = 28;
  const padT = 56;
  const padB = 52;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 13px Arial, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(`Subgroup Loan Approval Rates by ${attrLabel}: Historical vs. Baseline vs. Mitigated`, padL, 26);

  // Legend row
  const legends = [
    { label: 'Historical Truth', color: '#94a3b8' },
    { label: 'Baseline Model', color: '#b91c1c' },
    { label: 'Mitigated Model', color: '#1d4ed8' },
  ];
  let lx = padL;
  legends.forEach((l) => {
    ctx.fillStyle = l.color;
    ctx.fillRect(lx, 36, 10, 10);
    ctx.fillStyle = '#334155';
    ctx.font = '10.5px Arial, sans-serif';
    ctx.fillText(l.label, lx + 15, 45);
    lx += 128;
  });

  // Horizontal grid
  ctx.font = '10.5px monospace';
  for (let p = 0; p <= 100; p += 20) {
    const y = padT + (1 - p / 100) * plotH;
    ctx.strokeStyle = '#f1f5f9';
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    ctx.fillStyle = '#475569';
    ctx.textAlign = 'right';
    ctx.fillText(`${p}%`, padL - 8, y + 4);
  }

  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  const groups = baseAudit.subgroups;
  const groupSlot = plotW / Math.max(1, groups.length);
  const barW = Math.min(34, (groupSlot * 0.68) / 3);
  const gap = 4;

  groups.forEach((sg, idx) => {
    const mitSg = mitAudit.subgroups[idx];
    const center = padL + groupSlot * idx + groupSlot / 2;
    const totalBarsW = barW * 3 + gap * 2;
    const startX = center - totalBarsW / 2;

    const vals = [
      { v: sg.actualApprovalRate * 100, color: '#94a3b8' },
      { v: sg.predictedApprovalRate * 100, color: '#b91c1c' },
      { v: (mitSg?.predictedApprovalRate ?? sg.predictedApprovalRate) * 100, color: '#1d4ed8' },
    ];

    vals.forEach((item, bIdx) => {
      const h = (item.v / 100) * plotH;
      const bx = startX + bIdx * (barW + gap);
      const by = padT + plotH - h;
      ctx.fillStyle = item.color;
      ctx.fillRect(bx, by, barW, h);

      ctx.fillStyle = '#334155';
      ctx.font = '9.5px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${item.v.toFixed(0)}%`, bx + barW / 2, by - 4);
    });

    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 11px Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(sg.groupValue, center, padT + plotH + 18);
  });

  ctx.fillStyle = '#475569';
  ctx.font = '10.5px Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`${attrLabel} Subgroups (Test Set)`, padL + plotW / 2, H - 12);

  return canvas.toDataURL('image/png');
}

export function renderTradeoffCurvePng(
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute
): string {
  const W = 680;
  const H = 340;
  const { canvas, ctx } = createHiDpiCanvas(W, H);
  const pts = experiment.tradeoffCurve;
  const attrLabel = ATTRIBUTE_META[activeAttribute].label;

  const padL = 62;
  const padR = 62;
  const padT = 56;
  const padB = 50;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 13px Arial, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(`Accuracy–Fairness Pareto Trade-Off Curve (${attrLabel})`, padL, 26);

  // Legend
  ctx.fillStyle = '#1d4ed8';
  ctx.fillRect(padL, 36, 14, 3);
  ctx.fillStyle = '#1e293b';
  ctx.font = '10.5px Arial, sans-serif';
  ctx.fillText('Test Accuracy (%) — Left Axis', padL + 20, 42);

  ctx.fillStyle = '#15803d';
  ctx.fillRect(padL + 210, 36, 14, 3);
  ctx.fillStyle = '#1e293b';
  ctx.fillText('Disparate Impact Ratio — Right Axis (Rule ≥ 0.80)', padL + 230, 42);

  // Grid & Left/Right Y Ticks
  ctx.font = '10px monospace';
  for (let i = 0; i <= 5; i++) {
    const frac = i / 5;
    const y = padT + (1 - frac) * plotH;
    const accVal = 50 + frac * 50; // 50% to 100%
    const diVal = 0.4 + frac * 0.85; // 0.40 to 1.25

    ctx.strokeStyle = '#f1f5f9';
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    ctx.fillStyle = '#1d4ed8';
    ctx.textAlign = 'right';
    ctx.fillText(`${accVal.toFixed(0)}%`, padL - 8, y + 3);

    ctx.fillStyle = '#15803d';
    ctx.textAlign = 'left';
    ctx.fillText(diVal.toFixed(2), padL + plotW + 8, y + 3);
  }

  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // EEOC DI = 0.80 reference line
  const y080 = padT + (1 - (0.8 - 0.4) / 0.85) * plotH;
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = '#15803d';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(padL, y080);
  ctx.lineTo(padL + plotW, y080);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = '#15803d';
  ctx.font = 'bold 10px monospace';
  ctx.textAlign = 'right';
  ctx.fillText('EEOC 0.80 Threshold', padL + plotW - 6, y080 - 5);

  const xPos = (idx: number) =>
    padL + (pts.length > 1 ? (idx / (pts.length - 1)) * plotW : plotW / 2);

  // Accuracy Line
  ctx.strokeStyle = '#1d4ed8';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = xPos(idx);
    const y = padT + (1 - Math.max(0, Math.min(1, (p.accuracy - 50) / 50))) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // DI Line
  ctx.strokeStyle = '#15803d';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = xPos(idx);
    const y = padT + (1 - Math.max(0, Math.min(1, (p.disparateImpact - 0.4) / 0.85))) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Points & X Labels
  pts.forEach((p, idx) => {
    const x = xPos(idx);
    const yAcc = padT + (1 - Math.max(0, Math.min(1, (p.accuracy - 50) / 50))) * plotH;
    const yDi = padT + (1 - Math.max(0, Math.min(1, (p.disparateImpact - 0.4) / 0.85))) * plotH;

    ctx.fillStyle = '#1d4ed8';
    ctx.beginPath();
    ctx.arc(x, yAcc, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#15803d';
    ctx.beginPath();
    ctx.arc(x, yDi, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#475569';
    ctx.font = '10px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(p.shift.toFixed(2), x, padT + plotH + 16);
  });

  ctx.fillStyle = '#334155';
  ctx.font = '11px Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Threshold Calibration Shift (Δ)', padL + plotW / 2, H - 12);

  return canvas.toDataURL('image/png');
}

export function renderFeatureImportancePng(experiment: FullExperimentBundle): string {
  const W = 680;
  const H = 330;
  const { canvas, ctx } = createHiDpiCanvas(W, H);

  const features = experiment.activeBaselineEval.featureImportances.slice(0, 8);
  const padL = 205;
  const padR = 46;
  const padT = 56;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 13px Arial, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(`Normalized Feature Importances (${experiment.activeBaselineEval.modelName})`, 24, 26);

  // Legend
  ctx.fillStyle = '#1e40af';
  ctx.fillRect(24, 36, 10, 10);
  ctx.fillStyle = '#334155';
  ctx.font = '10.5px Arial, sans-serif';
  ctx.fillText('Financial / Credit Merit Signal', 40, 45);

  ctx.fillStyle = '#b91c1c';
  ctx.fillRect(216, 36, 10, 10);
  ctx.fillStyle = '#334155';
  ctx.fillText('Protected Demographic Attribute', 232, 45);

  const maxImp = Math.max(0.25, ...features.map((f) => f.importance));
  const rowH = plotH / Math.max(1, features.length);

  features.forEach((f, idx) => {
    const yCenter = padT + idx * rowH + rowH / 2;
    const barH = Math.min(18, rowH * 0.56);
    const barW = (f.importance / maxImp) * plotW;

    ctx.fillStyle = '#334155';
    ctx.font = '11px Arial, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(f.label.replace(' (Protected)', ''), padL - 12, yCenter + 4);

    ctx.fillStyle = f.isProtected ? '#b91c1c' : '#1e40af';
    ctx.fillRect(padL, yCenter - barH / 2, Math.max(2, barW), barH);

    ctx.fillStyle = '#0f172a';
    ctx.font = '10.5px monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`${(f.importance * 100).toFixed(1)}%`, padL + barW + 8, yCenter + 4);
  });

  ctx.strokeStyle = '#cbd5e1';
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.stroke();

  return canvas.toDataURL('image/png');
}

export async function buildEmbeddedFiguresBundle(
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute
): Promise<EmbeddedReportFigures> {
  const [coverFairness, biasPipeline, counterfactualPrism] = await Promise.all([
    fetchImageAsDataUri(REPORT_STATIC_IMAGES.coverFairness.src),
    fetchImageAsDataUri(REPORT_STATIC_IMAGES.biasPipeline.src),
    fetchImageAsDataUri(REPORT_STATIC_IMAGES.counterfactualPrism.src),
  ]);

  return {
    coverFairness,
    biasPipeline,
    counterfactualPrism,
    architectureDiagram: renderArchitectureDiagramPng(),
    rocCurveChart: renderRocCurvePng(experiment),
    subgroupDisparityChart: renderSubgroupDisparityPng(experiment, activeAttribute),
    tradeoffChart: renderTradeoffCurvePng(experiment, activeAttribute),
    featureImportanceChart: renderFeatureImportancePng(experiment),
  };
}
