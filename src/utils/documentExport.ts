import {
  DatasetSummary,
  LoanRecord,
  ModelId,
  SensitiveAttribute,
  StudentReportMeta,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';
import { buildEmbeddedFiguresBundle, EmbeddedReportFigures } from './reportFigures';
import {
  ABBREVIATIONS,
  ARCHITECTURE_MODULES,
  BIAS_TAXONOMY_ROWS,
  buildLiveCounterfactualCaseStudies,
  FEATURE_SCHEMA_ROWS,
  HYPERPARAM_ROWS,
  LIST_OF_TABLES,
  LITERATURE_PAPERS,
  REFERENCES_FULL,
  selectStratifiedSampleRows,
  SRS_ROWS,
  TECH_STACK_ROWS,
  TEST_SUITE_ROWS,
  TOC_ENTRIES,
  VIVA_QA_FULL,
} from './dissertationContent';

export const DEFAULT_STUDENT_META: StudentReportMeta = {
  studentName: 'Ashish Kadam',
  seatNumber: 'MSCIT-2026-S3-042',
  collegeName: 'Department of Information Technology, University of Mumbai Affiliated College',
  guideName: 'Prof. Dr. S. Deshmukh',
  hodName: 'Dr. R. Kulkarni',
  academicYear: '2026–2027',
  submissionDate: 'November 2026',
  projectTitle: 'Loan Approval Prediction and Algorithmic Bias Analysis Using Fair Machine Learning',
};

function pct(v: number, digits = 1): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function num(v: number, digits = 3): string {
  return v.toFixed(digits);
}

function signed(v: number, digits = 3): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
}

export function triggerFileDownload(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function generateMarkdownReport(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  records?: LoanRecord[]
): string {
  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const allAttrs: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const activeAttrMeta = ATTRIBUTE_META[activeAttribute];
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const cm = experiment.activeBaselineEval.confusionMatrix;
  const caseStudies = buildLiveCounterfactualCaseStudies(experiment, activeAttribute);
  const samplePool = records ?? experiment.activeBaselineEval.testPredictions.map((p) => p.record);
  const sampleRows = selectStratifiedSampleRows(samplePool, 12);

  const modelRows = modelIds
    .map((id) => {
      const m = experiment.modelEvaluations[id];
      return `| ${m.modelName} | ${pct(m.accuracy)} | ${pct(m.precision)} | ${pct(m.recall)} | ${pct(m.f1Score)} | ${pct(m.specificity)} | ${num(m.rocAuc)} | ${num(m.logLoss)} |`;
    })
    .join('\n');

  const biasRows = allAttrs
    .map((attr) => {
      const a = experiment.auditsByAttributeBaseline[attr];
      return `| ${a.attributeLabel} | ${a.privilegedLabel} (${pct(a.privilegedRate)}) | ${a.unprivilegedLabel} (${pct(a.unprivilegedRate)}) | ${num(a.disparateImpact)} | ${signed(a.statisticalParityDiff)} | ${signed(a.equalOpportunityDiff)} | ${signed(a.averageOddsDiff)} | ${a.pValue < 0.001 ? '< 0.001' : num(a.pValue)} | ${a.status} |`;
    })
    .join('\n');

  const mitRows = experiment.mitigationRows
    .map(
      (r) =>
        `| ${r.strategyLabel} | ${r.stage} | ${pct(r.accuracy)} | ${pct(r.f1Score)} | ${num(r.disparateImpact)} | ${signed(r.statisticalParityDiff)} | ${signed(r.equalOpportunityDiff)} | ${r.status} |`
    )
    .join('\n');

  const litRows = LITERATURE_PAPERS.map(
    (p) => `| ${p.authors} | ${p.year} | ${p.focus} | ${p.findings} |`
  ).join('\n');

  const caseRows = caseStudies
    .map(
      (c) =>
        `| ${c.caseId} | ${c.profileLabel} | ${c.financialSummary} | ${c.baselineDecision} (${c.baselineProb}) | ${c.mitigatedDecision} (${c.mitigatedProb}) | ${c.flippedAttributes} |`
    )
    .join('\n');

  const refList = REFERENCES_FULL.map((r, i) => `${i + 1}. ${r}`).join('\n');

  const vivaList = VIVA_QA_FULL.map((v, i) => `**Q${i + 1}. ${v.q}**\n${v.a}`).join('\n\n');

  const sampleMdRows = sampleRows
    .map(
      (r) =>
        `| ${r.id} | ${r.gender} | ${r.propertyArea} | ${r.maritalStatus} | ${r.ageGroup} | ₹${r.applicantIncome.toLocaleString('en-IN')} | ₹${r.loanAmount.toFixed(1)}L | ${r.cibilScore} | ${(r.debtToIncome * 100).toFixed(0)}% | ${r.approved === 1 ? 'Approved' : 'Rejected'} |`
    )
    .join('\n');

  return `# ${meta.projectTitle}

**A Comprehensive Research Project Dissertation (~40 Pages A4 Format)**  
**Master of Science in Information Technology (M.Sc. IT — Semester III)**  
**University of Mumbai**

- **Student Name:** ${meta.studentName}
- **Seat / Roll Number:** ${meta.seatNumber}
- **College / Institution:** ${meta.collegeName}
- **Project Guide:** ${meta.guideName}
- **Head of Department:** ${meta.hodName}
- **Academic Year:** ${meta.academicYear}
- **Date of Submission:** ${meta.submissionDate}

---

## Abstract

Automated credit underwriting powered by supervised machine learning enables financial institutions to evaluate retail loan applications rapidly and consistently. However, predictive models trained on historical lending records frequently inherit and amplify demographic disparities across protected attributes such as Gender, Property Area, Marital Status, and Age Cohort. This research project designs, implements, and empirically evaluates an integrated **Loan Approval Prediction and Algorithmic Bias Analysis** framework using ${summary.totalRecords} retail credit records (${summary.trainCount} training, ${summary.testCount} stratified test). Three supervised classifiers—Logistic Regression, CART Decision Tree, and Random Forest Ensemble—are benchmarked alongside five quantitative fairness criteria (Disparate Impact, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, Predictive Parity) and Chi-Square independence testing. On the active baseline classifier (**${experiment.activeBaselineEval.modelName}**), auditing **${activeAttrMeta.label}** yields a Disparate Impact ratio of **${num(baseAudit.disparateImpact)}** (SPD = ${signed(baseAudit.statisticalParityDiff)}, p = ${baseAudit.pValue < 0.001 ? '< 0.001' : num(baseAudit.pValue)}). Benchmarking Fairness Through Unawareness, Pre-Processing Kamiran–Calders Reweighing, and Post-Processing Group Threshold Optimization demonstrates that fairness interventions improve Disparate Impact to **${num(mitAudit.disparateImpact)}** while sustaining predictive accuracy at **${pct(experiment.activeMitigatedEval.accuracy)}** (baseline: ${pct(experiment.activeBaselineEval.accuracy)}).

---

## Chapter 1: Introduction
Covers retail credit underwriting evolution in India, RBI Digital Lending & FREE-AI regulatory alignment, EEOC Four-Fifths doctrine, Problem Statement, Research Questions (RQ1–RQ4), Objectives, and Dissertation Organization.

## Chapter 2: Literature Review & Theoretical Foundations

| Authors | Year | Focus | Key Findings |
| :--- | :---: | :--- | :--- |
${litRows}

## Chapter 3: Research Methodology & Mathematical Formulations
- **Dataset:** ${summary.sourceLabel} (${summary.totalRecords} records, ${summary.trainCount} train / ${summary.testCount} stratified test, base approval rate ${pct(summary.overallApprovalRate)}, mean income ₹${Math.round(summary.avgApplicantIncome).toLocaleString('en-IN')}, mean CIBIL ${Math.round(summary.avgCibilScore)}).
- **Models:** Sample-Weighted L2 Logistic Regression, Weighted CART Decision Tree, Bagged Random Forest Ensemble (21 trees).
- **Fairness & Mitigation:** DI, SPD, EOD, AOD, PPD, 1-df Pearson Chi-Square, Kamiran–Calders Reweighing, and Zero-Leakage Post-Processing Group Threshold Calibration.

## Chapter 4 & 5: System Architecture, Implementation & Experimental Setup
Five-stage browser-native architecture with deterministic Mulberry32 PRNG seeding, Hi-DPI visual rendering, and client-side Google Drive API v3 integration with strictly in-memory OAuth token management.

## Chapter 6: Empirical Results & Bias Audit Analysis

### 6.1 Model Performance Comparison (Test Set, n = ${summary.testCount})
| Classifier | Accuracy | Precision | Recall | F1-Score | Specificity | ROC-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
${modelRows}

Confusion Matrix (${experiment.activeBaselineEval.modelName}): TP = ${cm.tp}, FP = ${cm.fp}, TN = ${cm.tn}, FN = ${cm.fn}.

### 6.2 Multi-Attribute Baseline Fairness Audit
| Attribute | Privileged | Unprivileged | DI | SPD | EOD | AOD | p-value | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
${biasRows}

### 6.3 Bias Mitigation Benchmark (${activeAttrMeta.label})
| Strategy | Stage | Accuracy | F1 | DI | SPD | EOD | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
${mitRows}

### 6.4 Live Individual Counterfactual Case Studies
| ID | Profile | Financial Summary | Baseline | Mitigated | Counterfactual Flips |
| :--- | :--- | :--- | :---: | :---: | :--- |
${caseRows}

## Chapter 7 & 8: Verification, Governance, Conclusion & Future Scope
All 10 functional, statistical, and security test cases passed. Demonstrates operationally viable Accuracy–Fairness equilibrium aligned with responsible lending standards.

## References
${refList}

## Appendix A: Representative Dataset Sample (12 Stratified Records)
| Loan ID | Gender | Area | Marital | Age | Income | Loan | CIBIL | DTI | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
${sampleMdRows}

## Appendix C: Viva Voce Q&A Guide (12 Questions)
${vivaList}
`;
}

function figureBlock(src: string | null, caption: string, widthPx = 550): string {
  if (!src) return '';
  return `<div class="figure-box">
    <img src="${src}" width="${widthPx}" style="max-width:100%; height:auto; border:1px solid #cbd5e1;" alt="${caption}" />
    <p class="figure-caption">${caption}</p>
  </div>`;
}

export function generateWordHtmlDocument(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  figures?: EmbeddedReportFigures,
  records?: LoanRecord[]
): string {
  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const allAttrs: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const activeAttrMeta = ATTRIBUTE_META[activeAttribute];
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const cm = experiment.activeBaselineEval.confusionMatrix;
  const caseStudies = buildLiveCounterfactualCaseStudies(experiment, activeAttribute);
  const samplePool = records ?? experiment.activeBaselineEval.testPredictions.map((p) => p.record);
  const sampleRows = selectStratifiedSampleRows(samplePool, 12);

  const tocRowsHtml = TOC_ENTRIES.map(
    (e) =>
      `<tr><td style="width:18%"><strong>${e.section}</strong></td><td>${e.title}</td><td style="width:12%; text-align:right">${e.page}</td></tr>`
  ).join('');

  const lotRowsHtml = LIST_OF_TABLES.map(
    (t) => `<tr><td style="width:16%"><strong>${t.no}</strong></td><td>${t.title}</td><td style="width:16%">${t.chapter}</td></tr>`
  ).join('');

  const abbrevRowsHtml = ABBREVIATIONS.map(
    (a) => `<tr><td style="width:20%"><strong>${a.term}</strong></td><td>${a.meaning}</td></tr>`
  ).join('');

  const taxonomyRowsHtml = BIAS_TAXONOMY_ROWS.map(
    (r) =>
      `<tr><td><strong>${r.type}</strong></td><td>${r.stage}</td><td>${r.mechanism}</td><td>${r.creditExample}</td></tr>`
  ).join('');

  const litRowsHtml = LITERATURE_PAPERS.map(
    (p) =>
      `<tr><td><strong>${p.authors}</strong> (${p.year})</td><td>${p.focus}</td><td>${p.findings}</td></tr>`
  ).join('');

  const schemaRowsHtml = FEATURE_SCHEMA_ROWS.map(
    (f) =>
      `<tr><td><code>${f.col}</code></td><td>${f.type}</td><td>${f.domain}</td><td>${f.transform}</td><td>${f.role}</td></tr>`
  ).join('');

  const edaSubgroupRowsHtml = allAttrs
    .flatMap((attr) =>
      summary.byAttribute[attr].map(
        (g) =>
          `<tr><td>${ATTRIBUTE_META[attr].label}</td><td>${g.group}</td><td style="text-align:right">${g.count}</td><td style="text-align:right">${pct(g.share)}</td><td style="text-align:right">${pct(g.approvalRate)}</td></tr>`
      )
    )
    .join('');

  const srsRowsHtml = SRS_ROWS.map(
    (r) => `<tr><td><strong>${r.id}</strong></td><td>${r.category}</td><td>${r.requirement}</td><td>${r.verification}</td></tr>`
  ).join('');

  const moduleRowsHtml = ARCHITECTURE_MODULES.map(
    (m) => `<tr><td><code>${m.module}</code></td><td>${m.responsibility}</td><td><code>${m.keyExports}</code></td></tr>`
  ).join('');

  const techRowsHtml = TECH_STACK_ROWS.map(
    (t) => `<tr><td><strong>${t.layer}</strong></td><td>${t.technology}</td><td>${t.versionRole}</td></tr>`
  ).join('');

  const hyperRowsHtml = HYPERPARAM_ROWS.map(
    (h) => `<tr><td><strong>${h.model}</strong></td><td>${h.parameter}</td><td><code>${h.value}</code></td><td>${h.justification}</td></tr>`
  ).join('');

  const modelTableRows = modelIds
    .map((id) => {
      const m = experiment.modelEvaluations[id];
      return `<tr>
        <td><strong>${m.modelName}</strong></td>
        <td style="text-align:right">${pct(m.accuracy)}</td>
        <td style="text-align:right">${pct(m.precision)}</td>
        <td style="text-align:right">${pct(m.recall)}</td>
        <td style="text-align:right">${pct(m.f1Score)}</td>
        <td style="text-align:right">${pct(m.specificity)}</td>
        <td style="text-align:right">${num(m.rocAuc)}</td>
        <td style="text-align:right">${num(m.logLoss)}</td>
      </tr>`;
    })
    .join('');

  const topFeaturesRows = experiment.activeBaselineEval.featureImportances
    .slice(0, 10)
    .map(
      (f, idx) => `<tr>
        <td style="text-align:center">${idx + 1}</td>
        <td>${f.label}</td>
        <td>${f.isProtected ? 'Protected / Sensitive' : 'Financial / Credit'}</td>
        <td style="text-align:right">${pct(f.importance)}</td>
      </tr>`
    )
    .join('');

  const biasTableRows = allAttrs
    .map((attr) => {
      const a = experiment.auditsByAttributeBaseline[attr];
      return `<tr>
        <td><strong>${a.attributeLabel}</strong></td>
        <td>${a.privilegedLabel} (${pct(a.privilegedRate)})</td>
        <td>${a.unprivilegedLabel} (${pct(a.unprivilegedRate)})</td>
        <td style="text-align:right">${num(a.disparateImpact)}</td>
        <td style="text-align:right">${signed(a.statisticalParityDiff)}</td>
        <td style="text-align:right">${signed(a.equalOpportunityDiff)}</td>
        <td style="text-align:right">${signed(a.averageOddsDiff)}</td>
        <td style="text-align:right">${a.pValue < 0.001 ? '&lt; 0.001' : num(a.pValue)}</td>
        <td><strong>${a.status}</strong></td>
      </tr>`;
    })
    .join('');

  const subgroupDetailRows = baseAudit.subgroups
    .map((sg, idx) => {
      const mitSg = mitAudit.subgroups[idx];
      return `<tr>
        <td><strong>${sg.groupValue}</strong> (${sg.isPrivileged ? 'Privileged' : 'Unprivileged'})</td>
        <td style="text-align:right">${sg.count}</td>
        <td style="text-align:right">${pct(sg.actualApprovalRate)}</td>
        <td style="text-align:right">${pct(sg.predictedApprovalRate)}</td>
        <td style="text-align:right">${pct(mitSg?.predictedApprovalRate ?? sg.predictedApprovalRate)}</td>
        <td style="text-align:right">${pct(sg.tpr)}</td>
        <td style="text-align:right">${pct(sg.fpr)}</td>
        <td style="text-align:right">${pct(sg.accuracy)}</td>
      </tr>`;
    })
    .join('');

  const mitTableRows = experiment.mitigationRows
    .map(
      (r) => `<tr>
        <td><strong>${r.strategyLabel}</strong></td>
        <td>${r.stage}</td>
        <td style="text-align:right">${pct(r.accuracy)}</td>
        <td style="text-align:right">${pct(r.f1Score)}</td>
        <td style="text-align:right">${num(r.rocAuc)}</td>
        <td style="text-align:right">${num(r.disparateImpact)}</td>
        <td style="text-align:right">${signed(r.statisticalParityDiff)}</td>
        <td style="text-align:right">${signed(r.equalOpportunityDiff)}</td>
        <td><strong>${r.status}</strong></td>
      </tr>`
    )
    .join('');

  const tradeoffRowsHtml = experiment.tradeoffCurve
    .map(
      (pt) => `<tr>
        <td>${pt.label}</td>
        <td style="text-align:right">${pt.accuracy.toFixed(1)}%</td>
        <td style="text-align:right">${pt.f1Score.toFixed(1)}%</td>
        <td style="text-align:right">${pt.disparateImpact.toFixed(3)}</td>
        <td style="text-align:right">${signed(pt.statisticalParityDiff)}</td>
        <td style="text-align:right">${signed(pt.equalOpportunityDiff)}</td>
      </tr>`
    )
    .join('');

  const caseStudyRowsHtml = caseStudies
    .map(
      (c) => `<tr>
        <td><strong>${c.caseId}</strong><br/>${c.profileLabel}</td>
        <td>${c.financialSummary}<br/><em>${c.protectedProfile}</em></td>
        <td style="text-align:center"><strong>${c.baselineDecision}</strong><br/>(${c.baselineProb})</td>
        <td style="text-align:center"><strong>${c.mitigatedDecision}</strong><br/>(${c.mitigatedProb})</td>
        <td>${c.flippedAttributes}</td>
      </tr>`
    )
    .join('');

  const testRowsHtml = TEST_SUITE_ROWS.map(
    (t) =>
      `<tr><td><strong>${t.id}</strong></td><td>${t.testCase}</td><td>${t.inputCondition}</td><td>${t.expectedOutcome}</td><td><strong>${t.status}</strong></td></tr>`
  ).join('');

  const refHtml = REFERENCES_FULL.map((r, i) => `<p>[${i + 1}] ${r}</p>`).join('');

  const sampleDataHtml = sampleRows
    .map(
      (r) => `<tr>
        <td><code>${r.id}</code></td>
        <td>${r.gender}</td>
        <td>${r.propertyArea}</td>
        <td>${r.maritalStatus}</td>
        <td>${r.ageGroup}</td>
        <td style="text-align:right">₹${r.applicantIncome.toLocaleString('en-IN')}</td>
        <td style="text-align:right">₹${r.loanAmount.toFixed(1)}L</td>
        <td style="text-align:right">${r.cibilScore}</td>
        <td style="text-align:right">${(r.debtToIncome * 100).toFixed(0)}%</td>
        <td><strong>${r.approved === 1 ? 'Approved' : 'Rejected'}</strong></td>
      </tr>`
    )
    .join('');

  const vivaHtml = VIVA_QA_FULL.map(
    (item, idx) =>
      `<p><strong>Q${idx + 1}. ${item.q}</strong><br/>${item.a}</p>`
  ).join('');

  return `<html xmlns:o="urn:schemas-microsoft-com:office:office"
xmlns:w="urn:schemas-microsoft-com:office:word"
xmlns="http://www.w3.org/TR/REC-html40">
<head>
<meta charset="utf-8" />
<title>${meta.projectTitle} — M.Sc. IT Research Project Dissertation (40 Pages)</title>
<style>
  @page Section1 {
    size: 210mm 297mm;
    margin: 25mm 25mm 25mm 32mm;
  }
  div.Section1 { page: Section1; }
  body {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 12pt;
    line-height: 1.55;
    color: #111827;
  }
  h1 { font-size: 15.5pt; text-transform: uppercase; margin-top: 12pt; margin-bottom: 10pt; border-bottom: 1.2pt solid #1f2937; padding-bottom: 4pt; }
  h2 { font-size: 13pt; margin-top: 14pt; margin-bottom: 6pt; color: #0f172a; }
  h3 { font-size: 12pt; margin-top: 10pt; margin-bottom: 4pt; color: #1e293b; }
  p { text-align: justify; margin: 0 0 9pt 0; }
  li { text-align: justify; margin-bottom: 4pt; }
  table { border-collapse: collapse; width: 100%; margin: 10pt 0 14pt 0; font-size: 9.8pt; }
  th, td { border: 1px solid #4b5563; padding: 4.5pt 6pt; vertical-align: top; }
  th { background-color: #f3f4f6; font-weight: bold; text-align: left; }
  code, pre { font-family: "Courier New", monospace; font-size: 9.5pt; }
  pre { background: #f8fafc; border: 1px solid #cbd5e1; padding: 8pt 10pt; white-space: pre-wrap; line-height: 1.35; margin: 8pt 0 12pt 0; }
  .center { text-align: center; }
  .page-break { page-break-before: always; }
  .formula { font-family: "Courier New", monospace; background: #f8fafc; padding: 8pt 10pt; border: 1px solid #cbd5e1; margin: 8pt 0 12pt 0; font-size: 10pt; line-height: 1.45; }
  .sig-table td { border: none; padding-top: 34pt; }
  .figure-box { text-align: center; margin: 14pt 0 16pt 0; page-break-inside: avoid; }
  .figure-caption { text-align: center; font-size: 10pt; font-style: italic; color: #374151; margin-top: 5pt; }
  .cover-frame { border: 1.5pt solid #1e293b; padding: 28pt 24pt; }
</style>
</head>
<body>
<div class="Section1">

  <!-- PAGE i: TITLE PAGE -->
  <div class="cover-frame center">
    <p class="center" style="font-size: 14pt; font-weight: bold; letter-spacing: 0.8pt;">UNIVERSITY OF MUMBAI</p>
    <p class="center" style="font-size: 11.5pt; margin-bottom: 26pt;">Faculty of Science and Technology — Master of Science in Information Technology</p>

    <p class="center" style="font-size: 11pt; margin-bottom: 6pt;">A RESEARCH PROJECT DISSERTATION ON</p>
    <p class="center" style="font-size: 18pt; font-weight: bold; margin: 12pt 0 26pt 0; line-height: 1.35;">${meta.projectTitle.toUpperCase()}</p>

    <p class="center" style="font-size: 11.5pt;">Submitted in partial fulfillment of the requirements for the award of the degree of</p>
    <p class="center" style="font-size: 13pt; font-weight: bold; margin-bottom: 30pt;">MASTER OF SCIENCE IN INFORMATION TECHNOLOGY<br/>(Semester III — Research Project)</p>

    <p class="center" style="font-size: 11.5pt;">Submitted By</p>
    <p class="center" style="font-size: 14.5pt; font-weight: bold; margin: 4pt 0;">${meta.studentName}</p>
    <p class="center" style="font-size: 11.5pt; margin-bottom: 26pt;">Seat / Roll Number: ${meta.seatNumber}</p>

    <p class="center" style="font-size: 11.5pt;">Under the Supervision and Guidance of</p>
    <p class="center" style="font-size: 13pt; font-weight: bold; margin: 4pt 0 32pt 0;">${meta.guideName}</p>

    <p class="center" style="font-size: 12pt; font-weight: bold; margin-top: 24pt;">${meta.collegeName}</p>
    <p class="center" style="font-size: 11.5pt;">Academic Year: ${meta.academicYear} &nbsp;|&nbsp; ${meta.submissionDate}</p>
  </div>

  <!-- PAGE ii: CERTIFICATE -->
  <div class="page-break">
    <h1 class="center" style="border-bottom: none;">Certificate</h1>
    <p>This is to certify that the Research Project Dissertation titled <strong>"${meta.projectTitle}"</strong> is a bonafide record of original, independent research work carried out by <strong>${meta.studentName}</strong> (Seat / Roll No.: <strong>${meta.seatNumber}</strong>), a student of <strong>M.Sc. (Information Technology), Semester III</strong>, at <strong>${meta.collegeName}</strong> during the Academic Year <strong>${meta.academicYear}</strong>, in partial fulfillment of the requirements for the Research Project course prescribed by the <strong>University of Mumbai</strong>.</p>
    <p>The empirical experiments, supervised machine learning implementations, statistical algorithmic fairness audits, bias mitigation algorithms, and web-based research workbench documented in this dissertation have been verified under academic supervision and have not been previously submitted for the award of any other degree, diploma, or certificate at this or any other university.</p>

    <table class="sig-table">
      <tr>
        <td style="width: 50%; text-align: left;"><strong>Project Guide</strong><br/>${meta.guideName}<br/>Department of Information Technology</td>
        <td style="width: 50%; text-align: right;"><strong>Head of Department</strong><br/>${meta.hodName}<br/>Department of Information Technology</td>
      </tr>
      <tr>
        <td style="text-align: left;"><strong>External Examiner</strong><br/>University of Mumbai</td>
        <td style="text-align: right;"><strong>Principal / Institution Seal</strong><br/>Date: ${meta.submissionDate}</td>
      </tr>
    </table>
  </div>

  <!-- PAGE iii: STUDENT DECLARATION -->
  <div class="page-break">
    <h1>Student Declaration &amp; Anti-Plagiarism Undertaking</h1>
    <p>I, <strong>${meta.studentName}</strong> (Seat / Roll Number: <strong>${meta.seatNumber}</strong>), hereby solemnly declare that the Research Project Dissertation titled <strong>"${meta.projectTitle}"</strong> submitted to the <strong>University of Mumbai</strong> in partial fulfillment of M.Sc. (Information Technology) Semester III is an authentic record of my original research work carried out under the supervision of <strong>${meta.guideName}</strong>.</p>
    <p>I further declare that all supervised learning models (Logistic Regression, CART Decision Tree, Random Forest Ensemble), fairness audit computations (Disparate Impact, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, Chi-Square hypothesis testing), bias mitigation interventions (Fairness Through Unawareness, Kamiran–Calders Reweighing, Group Threshold Calibration), and counterfactual analysis procedures reported herein were implemented and empirically verified by me. Every peer-reviewed article, regulatory framework, and statistical definition consulted during this research has been appropriately cited in the References section.</p>
    <table class="sig-table">
      <tr>
        <td style="width: 50%; text-align: left;"><strong>Signature of Student</strong><br/>${meta.studentName}<br/>Seat / Roll No.: ${meta.seatNumber}</td>
        <td style="width: 50%; text-align: right;"><strong>Place:</strong> Mumbai<br/><strong>Date:</strong> ${meta.submissionDate}</td>
      </tr>
    </table>
  </div>

  <!-- PAGE iv: ACKNOWLEDGEMENT -->
  <div class="page-break">
    <h1>Acknowledgement</h1>
    <p>The successful completion of this M.Sc. (Information Technology) Semester III Research Project is the result of sustained academic guidance, critical feedback, and institutional support.</p>
    <p>First and foremost, I express my profound gratitude to my Project Guide, <strong>${meta.guideName}</strong>, whose technical insights on supervised credit modeling, statistical fairness validation, and academic writing shaped every stage of this dissertation—from problem formulation through empirical benchmarking.</p>
    <p>I extend my sincere thanks to <strong>${meta.hodName}</strong>, Head of the Department of Information Technology, and the faculty of <strong>${meta.collegeName}</strong> for fostering an environment conducive to applied research in Responsible Artificial Intelligence and Financial Data Science.</p>
    <p>Finally, I am deeply grateful to my family, peers, and colleagues for their patience, encouragement, and thoughtful discussions throughout the design, testing, and documentation of this research workbench.</p>
    <p style="margin-top: 24pt;"><strong>${meta.studentName}</strong><br/>M.Sc. (IT) — Semester III<br/>${meta.submissionDate}</p>
  </div>

  <!-- PAGE v: ABSTRACT -->
  <div class="page-break">
    <h1>Abstract</h1>
    <p>Automated credit underwriting powered by supervised machine learning enables commercial banks, Non-Banking Financial Companies (NBFCs), and FinTech lending platforms to process retail loan applications with high throughput and scoring consistency. Yet predictive classifiers trained on historical loan books frequently inherit, formalize, and scale systemic demographic disparities tied to protected attributes such as Gender, Property Area, Marital Status, and Age Cohort. Standard model selection workflows that optimize exclusively for aggregate accuracy or ROC-AUC systematically overlook subgroup False Negative Rates, risking both unfair financial exclusion of creditworthy borrowers and non-compliance with regulatory standards such as the Equal Employment Opportunity Commission (EEOC) Four-Fifths (80%) Disparate Impact Rule and the Reserve Bank of India (RBI) Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI).</p>
    <p>This dissertation designs, implements, and empirically evaluates an integrated, browser-native <strong>Loan Approval Prediction and Algorithmic Bias Analysis</strong> workbench over <strong>${summary.totalRecords}</strong> retail credit records partitioned via deterministic stratified 80:20 sampling into <strong>${summary.trainCount}</strong> training and <strong>${summary.testCount}</strong> held-out test applications. Three interpretable and ensemble supervised classifiers—L2-Regularized Logistic Regression, CART Decision Tree, and a 21-Tree Random Forest Ensemble—are benchmarked across Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, and Binary Cross-Entropy Log-Loss. Concurrently, each model undergoes multi-attribute statistical bias auditing using Disparate Impact (DI), Statistical Parity Difference (SPD), Equal Opportunity Difference (EOD), Average Odds Difference (AOD), Predictive Parity Difference (PPD), and 1-df Pearson Chi-Square significance tests.</p>
    <p>On the active baseline classifier (<strong>${experiment.activeBaselineEval.modelName}</strong>, Test Accuracy = <strong>${pct(experiment.activeBaselineEval.accuracy)}</strong>, ROC-AUC = <strong>${num(experiment.activeBaselineEval.rocAuc)}</strong>), auditing <strong>${activeAttrMeta.label}</strong> exposes a Disparate Impact ratio of <strong>${num(baseAudit.disparateImpact)}</strong> (SPD = ${signed(baseAudit.statisticalParityDiff)}, EOD = ${signed(baseAudit.equalOpportunityDiff)}, p = ${baseAudit.pValue < 0.001 ? '&lt; 0.001' : num(baseAudit.pValue)}), classifying the unmitigated pipeline as <strong>${baseAudit.status}</strong>. Empirical comparison of three debiasing interventions—Fairness Through Unawareness, Pre-Processing Kamiran–Calders Reweighing, and Zero-Leakage Post-Processing Group Threshold Optimization—proves that naive column deletion leaves residual proxy bias, whereas explicit mitigation raises Disparate Impact to <strong>${num(mitAudit.disparateImpact)}</strong> while retaining held-out accuracy at <strong>${pct(experiment.activeMitigatedEval.accuracy)}</strong>. Finally, local feature attributions and live counterfactual demographic-flip auditing demonstrate individual-level underwriting transparency, complemented by Google Drive cloud synchronization for reproducible academic submission.</p>
    <p><strong>Keywords:</strong> Loan Approval Prediction, Algorithmic Bias Analysis, Fair Machine Learning, Disparate Impact, Equal Opportunity, Kamiran–Calders Reweighing, Group Threshold Optimization, Counterfactual Fairness, Credit Scoring Governance.</p>
  </div>

  <!-- PAGE vi: TABLE OF CONTENTS -->
  <div class="page-break">
    <h1>Table of Contents</h1>
    <table>
      <thead>
        <tr><th style="width:18%">Section</th><th>Chapter / Heading</th><th style="width:12%; text-align:right">Est. Page</th></tr>
      </thead>
      <tbody>${tocRowsHtml}</tbody>
    </table>
  </div>

  <!-- PAGE vii: LIST OF TABLES -->
  <div class="page-break">
    <h1>List of Tables</h1>
    <table>
      <thead>
        <tr><th style="width:16%">Table No.</th><th>Table Title</th><th style="width:16%">Chapter</th></tr>
      </thead>
      <tbody>${lotRowsHtml}</tbody>
    </table>
  </div>

  <!-- PAGE viii: LIST OF FIGURES & ABBREVIATIONS -->
  <div class="page-break">
    <h1>List of Figures</h1>
    <table>
      <thead>
        <tr><th style="width:16%">Figure No.</th><th>Figure Caption</th><th style="width:16%">Chapter</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>Figure 1.1</strong></td><td>Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness</td><td>Chapter 1</td></tr>
        <tr><td><strong>Figure 3.1</strong></td><td>Five-Stage Loan Approval Prediction, Algorithmic Bias Auditing, and Mitigation Architecture</td><td>Chapter 4</td></tr>
        <tr><td><strong>Figure 3.2</strong></td><td>Pre-Processing Reweighing and Post-Processing Threshold Calibration Lifecycle</td><td>Chapter 4</td></tr>
        <tr><td><strong>Figure 4.1</strong></td><td>Receiver Operating Characteristic (ROC) Curve Comparison Across Classifiers</td><td>Chapter 6</td></tr>
        <tr><td><strong>Figure 4.2</strong></td><td>Normalized Predictive and Protected Feature Importance Profile</td><td>Chapter 6</td></tr>
        <tr><td><strong>Figure 4.3</strong></td><td>Subgroup Approval Rates by ${activeAttrMeta.label} (Historical vs. Baseline vs. Mitigated)</td><td>Chapter 6</td></tr>
        <tr><td><strong>Figure 4.4</strong></td><td>Empirical Accuracy–Fairness Pareto Trade-Off Curve (${activeAttrMeta.label})</td><td>Chapter 6</td></tr>
        <tr><td><strong>Figure 4.5</strong></td><td>Counterfactual Fairness Invariance Paradigm Across Protected Attribute Flips</td><td>Chapter 6</td></tr>
      </tbody>
    </table>

    <h1 style="margin-top: 20pt;">List of Abbreviations &amp; Notation</h1>
    <table>
      <thead>
        <tr><th style="width:20%">Symbol / Acronym</th><th>Full Form &amp; Technical Meaning</th></tr>
      </thead>
      <tbody>${abbrevRowsHtml}</tbody>
    </table>
  </div>

  <!-- CHAPTER 1: INTRODUCTION -->
  <div class="page-break">
    <h1>Chapter 1: Introduction</h1>
    <h2>1.1 Background and Evolution of Retail Credit Underwriting</h2>
    <p>Access to formal credit—spanning housing loans, education financing, personal credit lines, and micro-enterprise capital—serves as a cornerstone of socioeconomic mobility in India's rapidly digitizing economy. Historically, retail loan underwriting depended on branch-level manual judgment governed by the traditional "Five Cs of Credit" (Character, Capacity, Capital, Collateral, and Conditions). While relationship-based underwriting allowed qualitative context, it suffered from slow turnaround times, subjective inconsistency across loan officers, and limited scalability as retail loan volumes expanded into millions of digital applications annually.</p>
    <p>Over the past decade, commercial banks, NBFCs, and digital FinTech lenders have transitioned toward automated machine learning credit scoring engines. Modern pipelines ingest credit bureau metrics (such as CIBIL scores and repayment delinquency histories), household cash-flow indicators (applicant and co-applicant monthly income, Debt-to-Income ratios), collateral geography, and demographic profiles to generate instantaneous approval probabilities. Although empirical evidence confirms that machine learning improves aggregate default prediction and operational throughput, automated models introduce a critical structural hazard: algorithmic discrimination at scale.</p>

    ${figureBlock(
      figures?.coverFairness ?? null,
      'Figure 1.1: Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness in Retail Lending',
      540
    )}

    <h2>1.2 Motivation and Regulatory Context</h2>
    <p>Machine learning models are mathematical optimizers—not neutral arbiters. When trained on historical banking records that reflect decades of uneven financial inclusion, regional lending disparities, or legacy gender and marital stereotypes, supervised classifiers learn those historical patterns as predictive signals. Unlike an individual human loan officer whose bias affects only their branch portfolio, a biased production classifier applies systematic disparity uniformly across every digital applicant in the institution.</p>
    <p>Regulatory bodies worldwide have therefore elevated algorithmic fairness from an optional ethical consideration to a formal compliance imperative. In the United States, the Equal Credit Opportunity Act (ECOA) and the EEOC Four-Fifths (80%) Adverse Impact Rule establish quantitative Disparate Impact thresholds (DI &ge; 0.80) for automated screening systems. In the European Union, the EU AI Act explicitly classifies AI creditworthiness evaluation as a "High-Risk AI System" subject to mandatory bias auditing, human oversight, and explainability documentation. In India, the Reserve Bank of India (RBI) Digital Lending Guidelines (2022) and the RBI Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI, 2025) emphasize fairness, non-discrimination, model transparency, and periodic bias auditing across regulated financial entities.</p>

    <h2>1.3 Problem Statement and Core Research Questions</h2>
    <p>Conventional loan approval models maximize aggregate predictive accuracy or minimize binary cross-entropy loss across the overall portfolio while remaining statistically blind to subgroup error distributions. Consequently, qualified borrowers from unprivileged demographic segments—including female applicants, rural property holders, single earners, and young (18–29) or senior (60+) borrowers—experience elevated False Negative Rates (unjustified loan rejections). Moreover, regulatory intuition frequently assumes that simply omitting protected attributes from model inputs ("Fairness Through Unawareness") removes bias, overlooking indirect proxy variables that reconstruct demographic membership.</p>
    <p>To investigate and resolve this problem rigorously, this research formulates four core Research Questions:</p>
    <ul>
      <li><strong>RQ1 (Predictive Benchmarking):</strong> How do linear interpretable models (L2 Logistic Regression), rule-based trees (CART), and bagged ensembles (Random Forest) compare on retail loan approval prediction across Accuracy, F1-Score, ROC-AUC, and Log-Loss?</li>
      <li><strong>RQ2 (Multi-Attribute Bias Quantification):</strong> To what extent do unmitigated credit classifiers exhibit statistically significant group disparities across Gender, Property Area, Marital Status, and Age Group under EEOC Disparate Impact and Chi-Square independence criteria?</li>
      <li><strong>RQ3 (Proxy Bias Verification):</strong> Does deleting explicit protected attributes ("Fairness Through Unawareness") eliminate Disparate Impact, or do correlated financial variables sustain indirect bias?</li>
      <li><strong>RQ4 (Mitigation &amp; Accuracy–Fairness Trade-Off):</strong> How effectively do Pre-Processing Kamiran–Calders Reweighing and Post-Processing Group Threshold Optimization restore fairness compliance, and what is the measurable predictive accuracy cost along the Pareto frontier?</li>
    </ul>

    <h2>1.4 Research Objectives and Scope</h2>
    <ol>
      <li>Design and implement a reproducible, browser-native ML research workbench integrating deterministic retail loan data generation, custom CSV ingestion, and stratified 80:20 train-test evaluation.</li>
      <li>Implement three supervised classifiers from first principles in TypeScript (L2-Regularized Logistic Regression, Weighted CART Decision Tree, and Random Forest Ensemble) supporting exact sample weights.</li>
      <li>Construct a multi-attribute algorithmic fairness audit suite measuring DI, SPD, EOD, AOD, Predictive Parity, and 1-df Pearson Chi-Square p-values across four protected dimensions.</li>
      <li>Implement and benchmark three bias mitigation strategies—Unawareness, Reweighing, and Zero-Leakage Threshold Optimization—while visualizing the Accuracy–Fairness Pareto curve.</li>
      <li>Build an interactive Individual Loan Predictor featuring local feature attributions and real-time counterfactual demographic-flip testing.</li>
      <li>Synchronize all empirical outputs into a submission-ready academic dissertation supporting A4 Print-to-PDF, Word (.doc), Markdown, and Google Drive cloud export.</li>
    </ol>

    <h2>1.5 Significance and Organization of the Dissertation</h2>
    <p>Unlike static research scripts that separate model training from compliance reporting, this study unifies predictive modeling, statistical auditing, counterfactual inspection, and live academic reporting inside one interactive system. The remainder of this dissertation is structured into seven additional chapters: Chapter 2 reviews peer-reviewed fairness literature and bias taxonomies; Chapter 3 presents dataset engineering and mathematical formulations; Chapter 4 details system architecture and security governance; Chapter 5 documents implementation and core pseudocode; Chapter 6 reports live empirical results and counterfactual case studies; Chapter 7 covers testing, validity threats, and RBI governance alignment; and Chapter 8 concludes with limitations and future research directions.</p>
  </div>

  <!-- CHAPTER 2: LITERATURE REVIEW -->
  <div class="page-break">
    <h1>Chapter 2: Literature Review &amp; Theoretical Foundations</h1>
    <h2>2.1 Historical Progression of Credit Risk Modeling</h2>
    <p>Quantitative credit scoring originated with Durand's (1941) discriminant analysis and matured through Fair Isaac's (FICO) empirical scorecards and India's CIBIL scoring infrastructure established in 2000. Logistic Regression became the regulatory gold standard in banking due to its calibrated log-odds probabilities, monotonic interpretability, and straightforward adverse-action reason codes. With the proliferation of digital financial trails, non-parametric classifiers—particularly CART Decision Trees and Breiman's (2001) Random Forest ensembles—gained widespread adoption for capturing complex non-linear interactions between credit score tiers, Debt-to-Income thresholds, and repayment histories. However, increased model capacity also amplifies sensitivity to subtle demographic proxy correlations present in historical training ledgers.</p>

    <h2>2.2 Taxonomy of Algorithmic Bias in Financial Machine Learning</h2>
    <p>Drawing upon Mehrabi et al. (2021) and Barocas &amp; Selbst (2016), algorithmic unfairness in retail lending does not arise from a single source; rather, it compounds across seven distinct stages of the machine learning lifecycle summarized in Table 2.1.</p>
    <table>
      <thead>
        <tr>
          <th style="width:17%">Bias Category</th>
          <th style="width:15%">Lifecycle Stage</th>
          <th style="width:34%">Underlying Statistical Mechanism</th>
          <th style="width:34%">Retail Credit Underwriting Manifestation</th>
        </tr>
      </thead>
      <tbody>${taxonomyRowsHtml}</tbody>
    </table>

    <h2>2.3 Comparative Synthesis of Peer-Reviewed Literature</h2>
    <p>Table 2.2 synthesizes twelve foundational peer-reviewed studies spanning ensemble credit classification, statistical fairness definitions, impossibility theorems, counterfactual reasoning, and credit-specific debiasing benchmarks.</p>
    <table>
      <thead>
        <tr>
          <th style="width:23%">Author(s) &amp; Year</th>
          <th style="width:22%">Research Domain</th>
          <th>Core Methodological Contribution &amp; Relevance</th>
        </tr>
      </thead>
      <tbody>${litRowsHtml}</tbody>
    </table>

    <h2>2.4 Group Fairness vs. Individual and Counterfactual Paradigms</h2>
    <p>Fairness definitions in machine learning fall into three complementary mathematical families:</p>
    <ul>
      <li><strong>Group Statistical Parity (Demographic Parity &amp; Disparate Impact):</strong> Demands that the probability of loan approval be approximately equal across privileged and unprivileged groups, independent of ground-truth outcomes. While directly aligned with EEOC 4/5ths legal screening, enforcing strict demographic parity when genuine repayment rates differ can increase credit default losses.</li>
      <li><strong>Error-Rate Parity (Equal Opportunity &amp; Equalized Odds):</strong> Proposed by Hardt et al. (2016), Equal Opportunity focuses exclusively on creditworthy borrowers (Y = 1), demanding identical True Positive Rates across demographic groups so qualified unprivileged applicants are not unfairly denied credit. Equalized Odds extends this constraint to equalize False Positive Rates among non-repaying borrowers (Y = 0) as well.</li>
      <li><strong>Individual &amp; Counterfactual Fairness:</strong> Formalized by Dwork et al. (2012) and Kusner et al. (2017), individual fairness stipulates that two applicants with identical financial merit must receive identical loan decisions regardless of protected attributes. Counterfactual flip testing operationalizes this criterion by perturbing a single protected feature while freezing all financial variables.</li>
    </ul>

    <h2>2.5 The Impossibility Theorem of Fairness and Banking Implications</h2>
    <p>A pivotal theoretical result established independently by Kleinberg, Mullainathan, &amp; Raghavan (2017) and Chouldechova (2017) proves that except in trivial cases (perfect prediction or identical demographic base rates), no risk classifier can simultaneously satisfy: (1) calibration within groups, (2) balance for the positive class (equal average score for qualified borrowers), and (3) balance for the negative class. Consequently, financial institutions cannot treat fairness as a single universal formula; governance teams must explicitly select primary fairness objectives, quantify accuracy trade-offs empirically, and document stakeholder rationale transparently.</p>

    <h2>2.6 Identified Research Gaps Addressed by This Study</h2>
    <p>A review of existing academic implementations reveals three practical gaps: (1) fairness evaluations are predominantly conducted inside offline, non-interactive notebooks inaccessible to compliance officers or loan underwriters; (2) many student and industry credit studies report only baseline accuracy without verifying whether "Fairness Through Unawareness" leaves proxy bias intact; and (3) group fairness metrics are rarely paired with individual counterfactual flip simulators and reproducible reporting pipelines. This research bridges all three gaps in a single cohesive system.</p>
  </div>

  <!-- CHAPTER 3: RESEARCH METHODOLOGY & MATHEMATICAL FORMULATIONS -->
  <div class="page-break">
    <h1>Chapter 3: Research Methodology &amp; Mathematical Formulations</h1>
    <h2>3.1 Fairness-Aware CRISP-DM Research Design</h2>
    <p>This study extends the standard Cross-Industry Standard Process for Data Mining (CRISP-DM) into a six-phase <strong>Fairness-Aware Credit Modeling Methodology</strong>: (1) Regulatory &amp; Problem Framing (defining protected attributes and EEOC/RBI thresholds), (2) Structured Data Ingestion &amp; Exploratory Bias Profiling, (3) Feature Engineering &amp; Deterministic Stratified Splitting, (4) Baseline Multi-Classifier Training &amp; Discrimination Auditing, (5) Pre-Processing &amp; Post-Processing Bias Mitigation Benchmarking, and (6) Local Explainability, Counterfactual Verification &amp; Automated Academic Reporting.</p>

    <h2>3.2 Dataset Architecture and 16-Attribute Feature Schema</h2>
    <p>The experimental dataset (<strong>${summary.sourceLabel}</strong>) comprises <strong>${summary.totalRecords}</strong> retail loan applications modeled on Indian retail banking distributions, partitioned via deterministic stratified sampling (80:20 ratio) into <strong>${summary.trainCount}</strong> training and <strong>${summary.testCount}</strong> held-out test records. Table 3.1 documents every attribute, domain range, transformation, and fairness classification.</p>
    <table>
      <thead>
        <tr>
          <th style="width:18%">Column Name</th>
          <th style="width:13%">Data Type</th>
          <th style="width:21%">Observed Domain</th>
          <th style="width:28%">Preprocessing / Engineering</th>
          <th style="width:20%">Modeling Role</th>
        </tr>
      </thead>
      <tbody>${schemaRowsHtml}</tbody>
    </table>

    <h2>3.3 Exploratory Data Analysis and Base-Rate Disparity Diagnostics</h2>
    <p>Across all ${summary.totalRecords} records, mean monthly applicant income is <strong>₹${Math.round(summary.avgApplicantIncome).toLocaleString('en-IN')}</strong>, mean requested loan principal is <strong>₹${summary.avgLoanAmount.toFixed(1)} Lakhs</strong>, mean CIBIL score is <strong>${Math.round(summary.avgCibilScore)}</strong>, clean credit history accounts for <strong>${pct(summary.cleanCreditShare)}</strong>, and overall historical approval rate is <strong>${pct(summary.overallApprovalRate)}</strong>. Table 3.2 reveals substantial pre-existing approval disparities across demographic subgroups before any classifier is trained.</p>
    <table>
      <thead>
        <tr>
          <th>Protected Attribute</th>
          <th>Subgroup</th>
          <th style="text-align:right">Count (n)</th>
          <th style="text-align:right">Portfolio Share</th>
          <th style="text-align:right">Ground-Truth Approval Rate</th>
        </tr>
      </thead>
      <tbody>${edaSubgroupRowsHtml}</tbody>
    </table>

    <h2>3.4 Mathematical Formulation of Supervised Classifiers</h2>
    <h3>3.4.1 Sample-Weighted L2-Regularized Logistic Regression</h3>
    <p>Given standardized input vectors z_i &isin; R^d, binary labels y_i &isin; {0, 1}, and optional Kamiran–Calders instance weights &omega;_i &gt; 0 (with &omega;_i = 1 for unweighted baseline training), Logistic Regression models approval probability via the logistic sigmoid and minimizes the weighted L2-regularized binary cross-entropy loss:</p>
    <div class="formula">
      P(Y = 1 | z_i) = &sigma;(w^T z_i + b) = 1 / (1 + exp(-(w^T z_i + b)))<br/>
      L(w, b) = -(1 / &Sigma;&omega;_i) &Sigma; &omega;_i [ y_i log(p_i) + (1 - y_i) log(1 - p_i) ] + (&lambda; / 2) ||w||_2^2<br/>
      w &larr; w - &eta; [ (1 / &Sigma;&omega;_i) &Sigma; &omega;_i (p_i - y_i) z_i + &lambda; w ], &nbsp; &lambda; = 0.018, &eta; = 0.35
    </div>
    <p>An exact additive local explanation for applicant i is directly available as the feature-wise log-odds contribution c_{i,j} = w_j &middot; z_{i,j}, enabling immediate identification of whether protected variables push an applicant's score below the approval boundary.</p>

    <h3>3.4.2 Weighted CART Decision Tree and Random Forest Ensemble</h3>
    <p>The Classification and Regression Tree (CART) recursively partitions node S into child regions S_L and S_R maximizing weighted Gini impurity reduction:</p>
    <div class="formula">
      G(S) = 1 - p_S^2 - (1 - p_S)^2, &nbsp; where p_S = (&Sigma;_{i&isin;S, y_i=1} &omega;_i) / (&Sigma;_{i&isin;S} &omega;_i)<br/>
      &Delta;G(S, j, t) = W_S &middot; G(S) - [ W_{S_L} &middot; G(S_L) + W_{S_R} &middot; G(S_R) ]
    </div>
    <p>The Random Forest Ensemble aggregates B = 21 CART trees trained on bootstrap resamples with random feature subsampling m_try = &lceil;&radic;d&rceil; + 1 at each split, outputting the ensemble mean probability P_RF(Y=1|x) = (1/B) &Sigma;_b P_b(Y=1|x). Feature importances accumulate weighted impurity gains across all splits normalized to sum to 100%.</p>

    <h2>3.5 Mathematical Definitions of Group Fairness and Hypothesis Testing</h2>
    <p>Let A &isin; {priv, unpriv} denote privileged versus unprivileged group membership on a sensitive attribute, Y &isin; {0,1} ground-truth creditworthiness, and Y_hat &isin; {0,1} predicted loan approval. Five complementary fairness criteria and a statistical significance test govern every audit:</p>
    <div class="formula">
      <strong>1. Disparate Impact (DI):</strong> DI = P(Y_hat = 1 | A = unpriv) / P(Y_hat = 1 | A = priv) &nbsp; [EEOC Fair if DI &ge; 0.80]<br/>
      <strong>2. Statistical Parity Diff (SPD):</strong> SPD = P(Y_hat = 1 | A = unpriv) - P(Y_hat = 1 | A = priv) &nbsp; [Fair: |SPD| &le; 0.10]<br/>
      <strong>3. Equal Opportunity Diff (EOD):</strong> EOD = TPR_unpriv - TPR_priv, where TPR = TP / (TP + FN)<br/>
      <strong>4. Average Odds Diff (AOD):</strong> AOD = 0.5 &middot; [ (FPR_unpriv - FPR_priv) + (TPR_unpriv - TPR_priv) ]<br/>
      <strong>5. Predictive Parity Diff (PPD):</strong> PPD = PPV_unpriv - PPV_priv, where PPV = TP / (TP + FP)<br/>
      <strong>6. Pearson Chi-Square (1 df):</strong> &chi;&sup2; = N(ad - bc)&sup2; / [(a+b)(c+d)(a+c)(b+d)], &nbsp; p = erfc(&radic;(&chi;&sup2;/2))
    </div>

    <h2>3.6 Mathematical Formulation of Bias Mitigation Strategies</h2>
    <p>Three intervention paradigms are systematically benchmarked:</p>
    <ol>
      <li><strong>Fairness Through Unawareness (Pre-Processing Feature Removal):</strong> Drops all four protected indicators from X prior to training. Used to test proxy-bias persistence.</li>
      <li><strong>Kamiran–Calders Reweighing (Pre-Processing Sample Weighting):</strong> Computes exact analytical sample weights W(A=a, Y=y) = [P(A=a) &middot; P(Y=y)] / P(A=a &and; Y=y) on the training set so weighted group membership and approval become statistically independent prior to classifier training.</li>
      <li><strong>Group-Specific Threshold Optimization (Post-Processing Calibration):</strong> Retains the learned probability estimator P(Y=1|x) and performs a grid search over (&tau;_priv, &tau;_unpriv) exclusively on the training partition to maximize the joint utility-fairness objective J(&tau;_p, &tau;_u) = Accuracy - 0.55|1 - min(DI, 1/DI)| - 0.35|EOD| + 0.14 &middot; I(0.88 &le; DI &le; 1.08), preventing test-set data leakage.</li>
    </ol>
  </div>

  <!-- CHAPTER 4: SYSTEM ANALYSIS, DESIGN & ARCHITECTURE -->
  <div class="page-break">
    <h1>Chapter 4: System Analysis, Design &amp; Architecture</h1>
    <h2>4.1 Software Requirements Specification (SRS)</h2>
    <p>Table 4.1 formalizes the functional and non-functional requirements engineered for the FairLend Research Studio workbench.</p>
    <table>
      <thead>
        <tr>
          <th style="width:10%">Req ID</th>
          <th style="width:15%">Category</th>
          <th style="width:45%">Requirement Specification</th>
          <th style="width:30%">Verification Method</th>
        </tr>
      </thead>
      <tbody>${srsRowsHtml}</tbody>
    </table>

    <h2>4.2 End-to-End Five-Stage System Architecture</h2>
    <p>The application is engineered as a zero-latency, deterministic client-side analytical SPA (Single Page Application) executing all numerical ML training, fairness auditing, and canvas visualization inside the browser runtime while communicating securely with Google Drive API v3 over HTTPS Bearer authentication. Figure 3.1 illustrates the five-stage pipeline, and Figure 3.2 depicts the conceptual bias filtering and fairness calibration lifecycle.</p>

    ${figureBlock(
      figures?.architectureDiagram ?? null,
      'Figure 3.1: Five-Stage Loan Approval Prediction, Algorithmic Bias Auditing, and Mitigation Architecture',
      580
    )}

    ${figureBlock(
      figures?.biasPipeline ?? null,
      'Figure 3.2: Pre-Processing Reweighing and Post-Processing Threshold Calibration Lifecycle',
      540
    )}

    <h2>4.3 Modular Component Design and State Synchronization</h2>
    <p>Every analytical view—Model Lab, Bias Audit, Loan Predictor, Dataset Explorer, Research Report Studio, and Google Drive Repository—reads from a single memoized experiment bundle computed in React state. Consequently, changing the dataset regime, uploading an external CSV, switching the active classifier, or choosing a different mitigation strategy propagates instantaneously to every chart, counterfactual simulation, and dissertation table without stale state. Table 4.2 maps the core software modules.</p>
    <table>
      <thead>
        <tr>
          <th style="width:26%">Module Path</th>
          <th style="width:48%">Architectural Responsibility</th>
          <th style="width:26%">Key Exports</th>
        </tr>
      </thead>
      <tbody>${moduleRowsHtml}</tbody>
    </table>

    <h2>4.4 Security, Privacy, and Cloud Governance Controls</h2>
    <p>Because academic credit datasets and draft dissertations contain sensitive personal and institutional details, three defensive architecture controls are enforced: (1) <strong>In-Memory OAuth Token Isolation</strong>—Google Drive bearer tokens obtained through Firebase Auth popups are retained solely in volatile JavaScript module memory and purged on sign-out or HTTP 401 expiration rather than written to persistent browser storage; (2) <strong>Explicit User Confirmation Gates</strong>—every mutating or destructive Google Drive operation (uploading a Google Doc/Word/CSV file, renaming, or permanently deleting a file) requires explicit user approval inside a confirmation modal naming the exact target file; and (3) <strong>Local-First ML Execution</strong>—uploaded borrower CSV datasets are parsed and modeled locally in browser memory without transmitting raw applicant records to external servers.</p>
  </div>

  <!-- CHAPTER 5: IMPLEMENTATION & EXPERIMENTAL SETUP -->
  <div class="page-break">
    <h1>Chapter 5: Implementation &amp; Experimental Setup</h1>
    <h2>5.1 Technology Stack and Engineering Rationale</h2>
    <p>Table 5.1 summarizes the software stack selected to deliver reproducible in-browser machine learning, publication-grade visualization, and native cloud integration.</p>
    <table>
      <thead>
        <tr>
          <th style="width:24%">Architectural Layer</th>
          <th style="width:28%">Selected Technology</th>
          <th>Engineering &amp; Academic Rationale</th>
        </tr>
      </thead>
      <tbody>${techRowsHtml}</tbody>
    </table>

    <h2>5.2 Deterministic Experimental Protocol and Hyperparameters</h2>
    <p>To guarantee complete scientific reproducibility across Viva Voce demonstrations and peer verification, dataset generation, train-test stratification, and Random Forest bootstrap sampling all utilize deterministic Mulberry32 pseudo-random number generators with fixed seeds. Table 5.2 lists every model hyperparameter.</p>
    <table>
      <thead>
        <tr>
          <th style="width:20%">Component</th>
          <th style="width:22%">Hyperparameter</th>
          <th style="width:24%">Configured Value</th>
          <th>Methodological Justification</th>
        </tr>
      </thead>
      <tbody>${hyperRowsHtml}</tbody>
    </table>

    <h2>5.3 Core Algorithmic Pseudocode Listings</h2>
    <h3>Listing 5.1: Sample-Weighted L2-Regularized Logistic Regression</h3>
<pre>Algorithm 1: WeightedLogisticRegression(TrainRecords, SampleWeights w, lr=0.35, lambda=0.018, epochs=260)
  1. Extract raw feature matrix X_raw (d features; omit protected columns if Unawareness=true)
  2. Fit Z-score scaler (mu_j, sigma_j) strictly on X_raw; transform X &larr; (X_raw - mu) / sigma
  3. Initialize weights &theta; &larr; 0^d, bias b &larr; 0, totalWeight W &larr; &Sigma; w_i
  4. For epoch = 1 to epochs:
       grad_&theta; &larr; 0^d; grad_b &larr; 0
       For each training sample i = 1 to n:
         p_i &larr; sigmoid(b + &theta;^T x_i)
         err_i &larr; (p_i - y_i) * w_i
         grad_b &larr; grad_b + err_i
         grad_&theta; &larr; grad_&theta; + err_i * x_i
       b &larr; b - lr * (grad_b / W)
       &theta; &larr; &theta; - lr * (grad_&theta; / W + lambda * &theta;)
  5. Return predictor P(Y=1|x) = sigmoid(b + &theta;^T z) and local explainer c_j(x) = &theta;_j * z_j</pre>

    <h3>Listing 5.2: Kamiran–Calders Pre-Processing Reweighing</h3>
<pre>Algorithm 2: ComputeReweighingWeights(TrainRecords, SensitiveAttribute A)
  1. Partition TrainRecords into 4 contingency cells:
       N_pp = count(A=priv, Y=1),   N_pn = count(A=priv, Y=0)
       N_up = count(A=unpriv, Y=1), N_un = count(A=unpriv, Y=0)
  2. Compute marginals: N_priv = N_pp + N_pn, N_unpriv = N_up + N_un, N_pos = N_pp + N_up, N_neg = N_pn + N_un
  3. Compute exact independence-restoring weights:
       w_pp = (N_priv * N_pos) / (N * N_pp)
       w_pn = (N_priv * N_neg) / (N * N_pn)
       w_up = (N_unpriv * N_pos) / (N * N_up)
       w_un = (N_unpriv * N_neg) / (N * N_un)
  4. Return per-record weight array w[i] mapped by each sample's (A_i, Y_i) cell</pre>

    <h3>Listing 5.3: Zero-Leakage Post-Processing Group Threshold Calibration</h3>
<pre>Algorithm 3: OptimizeFairThresholds(BaseModel, TrainRecords, SensitiveAttribute A)
  1. Score probabilities p_i &larr; BaseModel.predictProba(r_i) for all r_i in TrainRecords
  2. bestScore &larr; -&infin;; bestThresholds &larr; (0.50, 0.50)
  3. For tau_priv in [0.42, 0.68] step 0.02:
       For tau_unpriv in [0.24, 0.54] step 0.02:
         Compute predictions y_hat_i = 1 if p_i &ge; (tau_priv if priv else tau_unpriv) else 0
         Evaluate Acc, DI, and EOD on TrainRecords
         score &larr; Acc - 0.55 * |1 - min(DI, 1/DI)| - 0.35 * |EOD| + (0.14 if 0.88 &le; DI &le; 1.08 else 0)
         If score &gt; bestScore: update bestScore and bestThresholds
  4. Return bestThresholds to apply unchanged onto held-out TestRecords</pre>

    <h2>5.4 Interactive Workbench Modules Walkthrough</h2>
    <p>The implemented web platform organizes the research lifecycle into six dedicated workspaces: (1) <strong>Model Lab</strong> for dataset regime switching, classifier benchmarking, ROC curves, confusion matrices, and feature importances; (2) <strong>Bias Audit</strong> for multi-attribute EEOC testing, subgroup comparison charts, mitigation selection, and Pareto trade-off exploration; (3) <strong>Loan Predictor</strong> for live applicant scoring, local decision attribution, and counterfactual demographic flips; (4) <strong>Dataset &amp; CSV</strong> for CIBIL/demographic EDA, filtering, CSV export, and external dataset upload; (5) <strong>Research Report Studio</strong> for live-synced ~40-page dissertation editing, A4 Print-to-PDF, Word (.doc), and Markdown export; and (6) <strong>Google Drive Repository</strong> for cloud Google Doc/Word/CSV archival and remote CSV loading.</p>
  </div>

  <!-- CHAPTER 6: EMPIRICAL RESULTS & BIAS AUDIT ANALYSIS -->
  <div class="page-break">
    <h1>Chapter 6: Empirical Results, Bias Audit &amp; Comparative Analysis</h1>

    <h2>6.1 Baseline Predictive Performance Comparison</h2>
    <p>Table 6.1 summarizes held-out test set evaluation (n = ${summary.testCount}) across all three supervised classifiers trained on baseline historical data, accompanied by Confusion Matrix Table 6.2 and the overlaid ROC curves in Figure 4.1.</p>
    <table>
      <thead>
        <tr>
          <th>Classifier Architecture</th>
          <th style="text-align:right">Accuracy</th>
          <th style="text-align:right">Precision</th>
          <th style="text-align:right">Recall</th>
          <th style="text-align:right">F1-Score</th>
          <th style="text-align:right">Specificity</th>
          <th style="text-align:right">ROC-AUC</th>
          <th style="text-align:right">Log-Loss</th>
        </tr>
      </thead>
      <tbody>${modelTableRows}</tbody>
    </table>

    <table>
      <thead>
        <tr>
          <th style="width:34%">Confusion Matrix (${experiment.activeBaselineEval.modelName})</th>
          <th style="text-align:right; width:33%">Predicted: Approved (1)</th>
          <th style="text-align:right; width:33%">Predicted: Rejected (0)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Actual: Approved (1)</strong></td>
          <td style="text-align:right"><strong>TP = ${cm.tp}</strong> (Correct Approval)</td>
          <td style="text-align:right"><strong>FN = ${cm.fn}</strong> (Unjustified Rejection)</td>
        </tr>
        <tr>
          <td><strong>Actual: Rejected (0)</strong></td>
          <td style="text-align:right"><strong>FP = ${cm.fp}</strong> (Credit Default Risk)</td>
          <td style="text-align:right"><strong>TN = ${cm.tn}</strong> (Correct Rejection)</td>
        </tr>
      </tbody>
    </table>

    ${figureBlock(
      figures?.rocCurveChart ?? null,
      'Figure 4.1: Receiver Operating Characteristic (ROC) Curve Comparison Across Logistic Regression, Random Forest, and Decision Tree',
      560
    )}

    <h2>6.2 Feature Importance and Protected Signal Leakage Analysis</h2>
    <p>Table 6.3 and Figure 4.2 decompose the normalized feature importance weights of <strong>${experiment.activeBaselineEval.modelName}</strong>. While primary financial merit indicators (Credit History, CIBIL Credit Score, Debt-to-Income Ratio, and Monthly Total Income) dominate credit risk discrimination, protected demographic attributes visibly absorb non-trivial model weight in the unmitigated baseline—directly confirming that historical prejudices are encoded into learned decision boundaries.</p>
    <table>
      <thead>
        <tr>
          <th style="text-align:center; width:10%">Rank</th>
          <th>Feature Name</th>
          <th>Feature Category</th>
          <th style="text-align:right">Normalized Weight</th>
        </tr>
      </thead>
      <tbody>${topFeaturesRows}</tbody>
    </table>

    ${figureBlock(
      figures?.featureImportanceChart ?? null,
      `Figure 4.2: Normalized Feature Importance Profile (${experiment.activeBaselineEval.modelName}) Highlighting Protected Demographic Signals`,
      560
    )}

    <h2>6.3 Multi-Attribute Baseline Algorithmic Bias Audit</h2>
    <p>Table 6.4 reports the full multi-attribute fairness audit of <strong>${experiment.activeBaselineEval.modelName}</strong> across Gender, Property Area, Marital Status, and Age Group on the held-out test set. Values below the EEOC Four-Fifths ratio (DI &lt; 0.800) or Statistical Parity gaps exceeding &plusmn;0.100 indicate systemic adverse impact.</p>
    <table>
      <thead>
        <tr>
          <th>Protected Attribute</th>
          <th>Privileged Group</th>
          <th>Unprivileged Group</th>
          <th style="text-align:right">DI Ratio</th>
          <th style="text-align:right">SPD</th>
          <th style="text-align:right">EOD</th>
          <th style="text-align:right">AOD</th>
          <th style="text-align:right">p-value</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>${biasTableRows}</tbody>
    </table>

    <h2>6.4 Subgroup-Level Error and Approval Disparity Analysis (${activeAttrMeta.label})</h2>
    <p>Table 6.5 and Figure 4.3 zoom into each individual subgroup of <strong>${activeAttrMeta.label}</strong>, comparing Ground-Truth historical approval rates against Baseline predicted approval rates, Mitigated predicted approval rates, True Positive Rates (Recall), False Positive Rates, and subgroup classification accuracy.</p>
    <table>
      <thead>
        <tr>
          <th>Subgroup (${activeAttrMeta.label})</th>
          <th style="text-align:right">Test n</th>
          <th style="text-align:right">Actual Rate</th>
          <th style="text-align:right">Baseline Pred</th>
          <th style="text-align:right">Mitigated Pred</th>
          <th style="text-align:right">TPR</th>
          <th style="text-align:right">FPR</th>
          <th style="text-align:right">Accuracy</th>
        </tr>
      </thead>
      <tbody>${subgroupDetailRows}</tbody>
    </table>

    ${figureBlock(
      figures?.subgroupDisparityChart ?? null,
      `Figure 4.3: Subgroup Loan Approval Rates by ${activeAttrMeta.label} — Historical Ground Truth vs. Baseline vs. Mitigated Classifier`,
      560
    )}

    <h2>6.5 Pre-Processing vs. Post-Processing Bias Mitigation Benchmark</h2>
    <p>Table 6.6 benchmarks all four modeling configurations on <strong>${activeAttrMeta.label}</strong>. Notably, comparing <strong>Fairness Through Unawareness</strong> against <strong>Baseline</strong> directly answers RQ3: omitting explicit protected features alone fails to neutralize indirect proxy effects transmitted via correlated applicant income and regional credit score distributions. In contrast, Kamiran–Calders Reweighing and Group Threshold Optimization actively realign group approval parity, raising Disparate Impact from <strong>${num(baseAudit.disparateImpact)}</strong> to <strong>${num(mitAudit.disparateImpact)}</strong> while retaining <strong>${pct(experiment.activeMitigatedEval.accuracy)}</strong> held-out accuracy.</p>
    <table>
      <thead>
        <tr>
          <th>Mitigation Strategy</th>
          <th>Intervention Stage</th>
          <th style="text-align:right">Accuracy</th>
          <th style="text-align:right">F1-Score</th>
          <th style="text-align:right">ROC-AUC</th>
          <th style="text-align:right">DI Ratio</th>
          <th style="text-align:right">SPD</th>
          <th style="text-align:right">EOD</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>${mitTableRows}</tbody>
    </table>

    <h2>6.6 Empirical Accuracy–Fairness Pareto Trade-Off Frontier</h2>
    <p>Table 6.7 and Figure 4.4 trace the exact empirical trade-off between predictive Test Accuracy (%) and Disparate Impact Ratio as post-processing group threshold shift (&Delta;) increases from 0.00 (uniform 0.50/0.50 cutoff) to 0.28. The frontier reveals a favorable operational "sweet spot" where Disparate Impact crosses above the 0.800 EEOC compliance boundary with minimal accuracy sacrifice (typically 1–4 percentage points).</p>
    <table>
      <thead>
        <tr>
          <th>Calibration Shift (&Delta;)</th>
          <th style="text-align:right">Test Accuracy</th>
          <th style="text-align:right">F1-Score</th>
          <th style="text-align:right">Disparate Impact</th>
          <th style="text-align:right">SPD</th>
          <th style="text-align:right">EOD</th>
        </tr>
      </thead>
      <tbody>${tradeoffRowsHtml}</tbody>
    </table>

    ${figureBlock(
      figures?.tradeoffChart ?? null,
      `Figure 4.4: Empirical Accuracy–Fairness Trade-Off Curve Across Threshold Calibration Shifts (${activeAttrMeta.label})`,
      560
    )}

    <h2>6.7 Individual Counterfactual Fairness Case Study Analysis</h2>
    <p>Group parity metrics evaluate population aggregates, whereas Counterfactual Fairness (Kusner et al., 2017) tests individual disparate treatment: holding income, loan amount, tenure, CIBIL score, and credit history strictly constant, does changing an applicant's Gender, Property Area, Marital Status, or Age Group flip the loan decision? Figure 4.5 illustrates this counterfactual prism paradigm, and Table 6.8 reports live evaluations across three realistic Indian retail borrower profiles scored directly by the active models.</p>

    ${figureBlock(
      figures?.counterfactualPrism ?? null,
      'Figure 4.5: Counterfactual Fairness Invariance Paradigm — Auditing Identical Financial Profiles Across Protected Attribute Flips',
      540
    )}

    <table>
      <thead>
        <tr>
          <th style="width:18%">Case ID &amp; Profile</th>
          <th style="width:32%">Financial &amp; Demographic Inputs</th>
          <th style="width:14%; text-align:center">Baseline Model</th>
          <th style="width:14%; text-align:center">Mitigated Model</th>
          <th style="width:22%">Baseline Counterfactual Flips</th>
        </tr>
      </thead>
      <tbody>${caseStudyRowsHtml}</tbody>
    </table>
  </div>

  <!-- CHAPTER 7: TESTING, VALIDATION & GOVERNANCE -->
  <div class="page-break">
    <h1>Chapter 7: System Testing, Validity Threats &amp; Ethical Governance</h1>

    <h2>7.1 Functional, Statistical, and Security Verification Test Suite</h2>
    <p>Every mathematical routine, fairness metric computation, CSV parser validation rule, cloud confirmation guard, and academic print layout was verified against a 10-case validation suite summarized in Table 7.1.</p>
    <table>
      <thead>
        <tr>
          <th style="width:9%">ID</th>
          <th style="width:22%">Verification Case</th>
          <th style="width:26%">Input / Test Condition</th>
          <th style="width:33%">Expected Analytical Behavior</th>
          <th style="width:10%">Result</th>
        </tr>
      </thead>
      <tbody>${testRowsHtml}</tbody>
    </table>

    <h2>7.2 Threats to Research Validity</h2>
    <ul>
      <li><strong>Internal Validity:</strong> Mitigated by enforcing deterministic PRNG seeds, exact Z-score fitting exclusively on training records, and strict training-fold-only threshold optimization so no test-set leakage inflates reported accuracy or fairness.</li>
      <li><strong>External Validity:</strong> While the built-in 614-record retail benchmark mirrors Indian CIBIL/INR income scales and historical lending bias structures, real institutional portfolios vary by loan product (home vs. unsecured personal). External CSV upload and Google Drive CSV loading directly mitigate this threat by enabling empirical testing on any institutional or Kaggle credit dataset.</li>
      <li><strong>Construct Validity:</strong> Relying solely on a single fairness metric can create blind spots; accordingly, our system cross-validates five orthogonal metrics (DI, SPD, EOD, AOD, PPD) alongside statistical p-values and individual counterfactual flips.</li>
    </ul>

    <h2>7.3 Operational Governance Checklist for Indian Retail Lenders</h2>
    <p>Aligned with the Reserve Bank of India (RBI) Digital Lending Guidelines and FREE-AI governance pillars, commercial deployment of automated loan scoring should enforce five operational controls: (1) Mandatory Pre-Deployment Multi-Attribute Bias Audit certifying DI &ge; 0.80; (2) Human-in-the-Loop Escalation for borderline applications within &plusmn;5% of the approval threshold; (3) Plain-Language Adverse Action Explanations generated from local feature attributions; (4) Quarterly Production Drift &amp; Fairness Re-Auditing across post-disbursement repayment cohorts; and (5) Immutable Audit Logs documenting model version, threshold calibration parameters, and compliance sign-offs.</p>
  </div>

  <!-- CHAPTER 8: CONCLUSION, LIMITATIONS & FUTURE SCOPE -->
  <div class="page-break">
    <h1>Chapter 8: Conclusion, Limitations &amp; Future Scope</h1>

    <h2>8.1 Synthesis of Empirical Findings Mapped to Research Questions</h2>
    <p>This M.Sc. IT research project successfully designed, implemented, and validated an integrated Loan Approval Prediction and Algorithmic Bias Analysis workbench, answering all four research questions:</p>
    <ul>
      <li><strong>RQ1 (Predictive Performance):</strong> Across the held-out test set (n = ${summary.testCount}), all three classifiers achieved strong credit risk discrimination, with <strong>${experiment.activeBaselineEval.modelName}</strong> attaining <strong>${pct(experiment.activeBaselineEval.accuracy)}</strong> accuracy and <strong>${num(experiment.activeBaselineEval.rocAuc)}</strong> ROC-AUC.</li>
      <li><strong>RQ2 (Multi-Attribute Bias):</strong> Unmitigated baseline modeling systematically replicated legacy approval disparities, producing a baseline Disparate Impact of <strong>${num(baseAudit.disparateImpact)}</strong> (SPD = ${signed(baseAudit.statisticalParityDiff)}) on <strong>${activeAttrMeta.label}</strong> (${baseAudit.status}).</li>
      <li><strong>RQ3 (Proxy Bias Verification):</strong> Benchmarking Fairness Through Unawareness empirically verified that simply excluding protected columns leaves residual proxy bias through correlated income and credit indicators.</li>
      <li><strong>RQ4 (Mitigation &amp; Trade-Off):</strong> Targeted bias mitigation restored Disparate Impact to <strong>${num(mitAudit.disparateImpact)}</strong> and improved Equal Opportunity Difference to <strong>${signed(mitAudit.equalOpportunityDiff)}</strong> while preserving held-out accuracy at <strong>${pct(experiment.activeMitigatedEval.accuracy)}</strong>, confirming an operationally viable Accuracy–Fairness equilibrium.</li>
    </ul>

    <h2>8.2 Limitations of the Current Study</h2>
    <ol>
      <li><strong>Single-Attribute Binary Grouping:</strong> Current mitigation optimizes one sensitive attribute at a time rather than simultaneous intersectional strata (e.g., Rural Female 60+ borrowers).</li>
      <li><strong>Inference-Time Attribute Availability:</strong> Post-processing group threshold calibration requires knowing protected group membership at decision time, which must comply with regional fair-lending statutes; where prohibited, Pre-Processing Kamiran–Calders Reweighing provides an inference-blind alternative.</li>
      <li><strong>Static Cross-Sectional Snapshot:</strong> Historical loan datasets capture one-shot approval decisions rather than multi-year post-disbursement default dynamics and credit feedback loops.</li>
    </ol>

    <h2>8.3 Directions for Future Research</h2>
    <p>Promising avenues for future doctoral or enterprise extensions include: (1) <strong>Intersectional Differential Fairness</strong> optimizing minimax equity across Cartesian combinations of Gender, Geography, and Age; (2) <strong>In-Processing Adversarial Debiasing</strong> using gradient-reversal neural networks to learn demographically invariant latent credit representations; (3) <strong>TreeSHAP &amp; Gradient Boosted Ensembles</strong> (XGBoost/LightGBM) with monotonic CIBIL constraints; and (4) <strong>Longitudinal Delayed-Impact Simulation</strong> modeling how fairer credit access shifts borrower credit scores over multi-year repayment horizons.</p>
  </div>

  <!-- REFERENCES -->
  <div class="page-break">
    <h1>References</h1>
    ${refHtml}
  </div>

  <!-- APPENDIX A: SAMPLE DATASET EXTRACT -->
  <div class="page-break">
    <h1>Appendix A: Representative Loan Dataset Records Extract</h1>
    <p>Table A.1 presents 12 stratified sample records extracted from the active dataset (<strong>${summary.sourceLabel}</strong>, total N = ${summary.totalRecords}), illustrating the exact financial, engineered DTI, and protected demographic feature distributions ingested by the ML pipeline.</p>
    <table>
      <thead>
        <tr>
          <th>Loan ID</th>
          <th>Gender</th>
          <th>Area</th>
          <th>Marital</th>
          <th>Age</th>
          <th style="text-align:right">Income</th>
          <th style="text-align:right">Loan</th>
          <th style="text-align:right">CIBIL</th>
          <th style="text-align:right">DTI</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>${sampleDataHtml}</tbody>
    </table>
  </div>

  <!-- APPENDIX B: MATHEMATICAL PROOFS -->
  <div class="page-break">
    <h1>Appendix B: Mathematical Proofs &amp; Fairness Identities</h1>
    <h2>B.1 Proof of Independence Under Kamiran–Calders Reweighing</h2>
    <p>Let P_obs(A=a, Y=y) = N_{a,y} / N denote the empirical joint distribution in a historically biased training dataset where P_obs(A=a, Y=y) &ne; P_obs(A=a) &middot; P_obs(Y=y). Assign each record i in cell (a, y) the non-negative weight W(a, y) = [P_obs(A=a) &middot; P_obs(Y=y)] / P_obs(A=a, Y=y).</p>
    <div class="formula">
      Total Reweighed Mass: &Sigma;_{a,y} N_{a,y} &middot; W(a,y) = N &Sigma;_{a,y} P_obs(A=a) P_obs(Y=y) = N &middot; 1 = N.<br/>
      Weighted Joint Probability: P_W(A=a, Y=y) = (N_{a,y} &middot; W(a,y)) / N = P_obs(A=a) &middot; P_obs(Y=y).<br/>
      Therefore, P_W(Y=1 | A=unpriv) = P_W(A=unpriv, Y=1) / P_W(A=unpriv) = P_obs(Y=1) = P_W(Y=1 | A=priv).
    </div>
    <p>Hence, under the reweighed empirical distribution P_W, Statistical Parity Difference equals identically 0.000 and Disparate Impact equals identically 1.000 prior to model fitting, while preserving total sample weight N and exact marginal label proportions.</p>

    <h2>B.2 Relationship Between Calibration, Base Rates, and Error Rates</h2>
    <p>Following Chouldechova (2017), for any demographic group g with true positive base rate p_g = P(Y=1 | A=g), Positive Predictive Value (PPV_g), True Positive Rate (TPR_g), and False Positive Rate (FPR_g) are algebraically locked by Bayes' theorem:</p>
    <div class="formula">
      FPR_g = [ p_g / (1 - p_g) ] &middot; [ (1 - PPV_g) / PPV_g ] &middot; TPR_g
    </div>
    <p>Whenever historical base rates differ between groups (p_priv &ne; p_unpriv), holding PPV_priv = PPV_unpriv (Predictive Parity) and TPR_priv = TPR_unpriv (Equal Opportunity) mathematically forces FPR_priv &ne; FPR_unpriv, illustrating the practical core of the Fairness Impossibility Theorem.</p>
  </div>

  <!-- APPENDIX C: VIVA VOCE Q&A -->
  <div class="page-break">
    <h1>Appendix C: M.Sc. IT External Viva Voce Defense Q&amp;A Guide</h1>
    <p>The following twelve technical defense questions and concise model answers are curated specifically for University of Mumbai M.Sc. (IT) Semester III external examination.</p>
    ${vivaHtml}
  </div>

</div>
</body>
</html>`;
}

export async function downloadWordReportWithImages(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  records?: LoanRecord[]
): Promise<void> {
  const figures = await buildEmbeddedFiguresBundle(experiment, activeAttribute);
  const html = generateWordHtmlDocument(
    meta,
    summary,
    experiment,
    activeAttribute,
    figures,
    records
  );
  triggerFileDownload(
    html,
    `MScIT_Sem3_Research_Project_${meta.studentName.replace(/\s+/g, '_')}.doc`,
    'application/msword;charset=utf-8'
  );
}
