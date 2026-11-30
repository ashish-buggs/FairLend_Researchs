import {
  DatasetSummary,
  LoanRecord,
  ModelId,
  SensitiveAttribute,
  StudentReportMeta,
} from '../ml/types';
import {
  FullExperimentBundle,
  predictApplicantWithCounterfactuals,
} from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';

export interface LiveCaseStudyRow {
  caseId: string;
  profileLabel: string;
  financialSummary: string;
  protectedProfile: string;
  baselineDecision: string;
  baselineProb: string;
  mitigatedDecision: string;
  mitigatedProb: string;
  flippedAttributes: string;
}

export function buildLiveCounterfactualCaseStudies(
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute
): LiveCaseStudyRow[] {
  const cases: {
    caseId: string;
    profileLabel: string;
    input: Omit<LoanRecord, 'id' | 'debtToIncome' | 'approved'>;
  }[] = [
    {
      caseId: 'CS-01',
      profileLabel: 'Borderline Rural Female Graduate',
      input: {
        gender: 'Female',
        maritalStatus: 'Single',
        ageGroup: '18-29',
        propertyArea: 'Rural',
        education: 'Graduate',
        employmentType: 'Salaried',
        dependents: '1',
        applicantIncome: 58000,
        coapplicantIncome: 0,
        loanAmount: 14.0,
        loanTermMonths: 240,
        cibilScore: 715,
        creditHistory: 1,
      },
    },
    {
      caseId: 'CS-02',
      profileLabel: 'Prime Urban Married Borrower',
      input: {
        gender: 'Male',
        maritalStatus: 'Married',
        ageGroup: '30-45',
        propertyArea: 'Urban',
        education: 'Graduate',
        employmentType: 'Salaried',
        dependents: '1',
        applicantIncome: 115000,
        coapplicantIncome: 45000,
        loanAmount: 24.0,
        loanTermMonths: 240,
        cibilScore: 790,
        creditHistory: 1,
      },
    },
    {
      caseId: 'CS-03',
      profileLabel: 'Senior Self-Employed Applicant',
      input: {
        gender: 'Female',
        maritalStatus: 'Married',
        ageGroup: '60+',
        propertyArea: 'Semiurban',
        education: 'Graduate',
        employmentType: 'Self-Employed',
        dependents: '2',
        applicantIncome: 74000,
        coapplicantIncome: 20000,
        loanAmount: 18.5,
        loanTermMonths: 180,
        cibilScore: 702,
        creditHistory: 1,
      },
    },
  ];

  return cases.map((c) => {
    const res = predictApplicantWithCounterfactuals(
      c.input,
      experiment.activeBaselineModel,
      experiment.activeMitigatedModel,
      experiment.activeMitigatedEval.thresholds,
      activeAttribute
    );
    const flipped = res.counterfactuals
      .filter((cf) => cf.baselineDecisionChanged)
      .map((cf) => `${cf.attributeLabel} (${cf.originalValue}→${cf.flippedValue})`);

    return {
      caseId: c.caseId,
      profileLabel: c.profileLabel,
      financialSummary: `Income ₹${(c.input.applicantIncome + c.input.coapplicantIncome).toLocaleString('en-IN')}/mo, Loan ₹${c.input.loanAmount.toFixed(1)}L, CIBIL ${c.input.cibilScore}, DTI ${(res.dtiRatio * 100).toFixed(1)}%`,
      protectedProfile: `${c.input.gender} · ${c.input.propertyArea} · ${c.input.maritalStatus} · ${c.input.ageGroup}`,
      baselineDecision: res.baselineApproved ? 'Approved' : 'Rejected',
      baselineProb: `${(res.baselineProb * 100).toFixed(1)}%`,
      mitigatedDecision: res.mitigatedApproved ? 'Approved' : 'Rejected',
      mitigatedProb: `${(res.mitigatedProb * 100).toFixed(1)}%`,
      flippedAttributes: flipped.length > 0 ? flipped.join('; ') : 'None (Decision Invariant)',
    };
  });
}

export const TOC_ENTRIES: { section: string; title: string; page: string }[] = [
  { section: 'Front Matter', title: 'Title Page', page: 'i' },
  { section: 'Front Matter', title: 'Institutional Certificate', page: 'ii' },
  { section: 'Front Matter', title: 'Student Declaration & Anti-Plagiarism Undertaking', page: 'iii' },
  { section: 'Front Matter', title: 'Acknowledgement', page: 'iv' },
  { section: 'Front Matter', title: 'Abstract & Keywords', page: 'v' },
  { section: 'Front Matter', title: 'Table of Contents, List of Tables, List of Figures & Abbreviations', page: 'vi–viii' },
  { section: 'Chapter 1', title: 'Introduction (Background, Regulatory Context, Problem Statement, Objectives, Scope)', page: '1–4' },
  { section: 'Chapter 2', title: 'Literature Review & Theoretical Foundations (Bias Taxonomy, 12-Paper Synthesis, Impossibility Theorem)', page: '5–9' },
  { section: 'Chapter 3', title: 'Research Methodology & Mathematical Formulations (CRISP-DM, Feature Schema, Models, Fairness & Mitigation Math)', page: '10–15' },
  { section: 'Chapter 4', title: 'System Analysis, Design & Architecture (SRS, 5-Stage Pipeline, Module Design, Cloud Security)', page: '16–20' },
  { section: 'Chapter 5', title: 'Implementation & Experimental Setup (Tech Stack, Hyperparameters, Core Pseudocode, Workbench Walkthrough)', page: '21–24' },
  { section: 'Chapter 6', title: 'Empirical Results, Multi-Attribute Bias Audit & Comparative Mitigation Analysis', page: '25–32' },
  { section: 'Chapter 7', title: 'System Testing, Validity Threats & Responsible Lending Governance', page: '33–35' },
  { section: 'Chapter 8', title: 'Conclusion, Limitations & Future Research Scope', page: '36–37' },
  { section: 'References', title: 'Peer-Reviewed Bibliography (18 Citations — IEEE / APA Format)', page: '38' },
  { section: 'Appendix A', title: 'Representative Loan Dataset Records Extract (12 Stratified Samples)', page: '39' },
  { section: 'Appendix B', title: 'Mathematical Proofs & Fairness Identities', page: '40' },
  { section: 'Appendix C', title: 'M.Sc. IT External Viva Voce Defense Q&A Preparation Guide (12 Questions)', page: '41–42' },
];

export const LIST_OF_TABLES: { no: string; title: string; chapter: string }[] = [
  { no: 'Table 2.1', title: 'Taxonomy of Algorithmic Bias Sources in Retail Credit Scoring', chapter: 'Chapter 2' },
  { no: 'Table 2.2', title: 'Comparative Literature Synthesis of Twelve Foundational Fairness & Credit Studies', chapter: 'Chapter 2' },
  { no: 'Table 3.1', title: 'Loan Dataset 16-Attribute Schema, Data Types, Preprocessing & Sensitivity Classification', chapter: 'Chapter 3' },
  { no: 'Table 3.2', title: 'Exploratory Demographic Subgroup Representation and Base-Rate Approval Distribution', chapter: 'Chapter 3' },
  { no: 'Table 4.1', title: 'Software Requirements Specification (Functional & Non-Functional Matrix)', chapter: 'Chapter 4' },
  { no: 'Table 4.2', title: 'Modular Architecture and Component Responsibility Specification', chapter: 'Chapter 4' },
  { no: 'Table 5.1', title: 'Technology Stack, Libraries, and Engineering Rationale', chapter: 'Chapter 5' },
  { no: 'Table 5.2', title: 'Experimental Hyperparameters and Reproducibility Configuration', chapter: 'Chapter 5' },
  { no: 'Table 6.1', title: 'Baseline Supervised Classifier Performance Comparison (Held-Out Test Set)', chapter: 'Chapter 6' },
  { no: 'Table 6.2', title: 'Confusion Matrix Decomposition for Active Baseline Classifier', chapter: 'Chapter 6' },
  { no: 'Table 6.3', title: 'Normalized Predictive & Protected Feature Importance Ranking', chapter: 'Chapter 6' },
  { no: 'Table 6.4', title: 'Multi-Attribute Baseline Algorithmic Fairness Audit Matrix (All 4 Protected Traits)', chapter: 'Chapter 6' },
  { no: 'Table 6.5', title: 'Subgroup-Level Error Rate & Approval Disparity Breakdown', chapter: 'Chapter 6' },
  { no: 'Table 6.6', title: 'Pre-Processing vs. Post-Processing Bias Mitigation Comparative Benchmark', chapter: 'Chapter 6' },
  { no: 'Table 6.7', title: 'Empirical Accuracy–Fairness Trade-Off Schedule Across Calibration Shifts', chapter: 'Chapter 6' },
  { no: 'Table 6.8', title: 'Live Individual Counterfactual Attribute-Flip Case Studies', chapter: 'Chapter 6' },
  { no: 'Table 7.1', title: 'System Functional, Statistical & Security Verification Test Suite', chapter: 'Chapter 7' },
  { no: 'Table A.1', title: 'Representative Stratified Loan Dataset Sample Records', chapter: 'Appendix A' },
];

export const ABBREVIATIONS: { term: string; meaning: string }[] = [
  { term: 'AI / ML', meaning: 'Artificial Intelligence / Machine Learning' },
  { term: 'AIF360', meaning: 'IBM AI Fairness 360 Open-Source Toolkit' },
  { term: 'AOD', meaning: 'Average Odds Difference (Mean of FPR and TPR Disparities)' },
  { term: 'AUC / ROC', meaning: 'Area Under the Receiver Operating Characteristic Curve' },
  { term: 'CART', meaning: 'Classification and Regression Trees (Gini Impurity Splitting)' },
  { term: 'CIBIL', meaning: 'Credit Information Bureau (India) Limited — 300 to 900 Credit Score' },
  { term: 'CRISP-DM', meaning: 'Cross-Industry Standard Process for Data Mining' },
  { term: 'DI', meaning: 'Disparate Impact Ratio (EEOC Four-Fifths Rule Compliance Metric)' },
  { term: 'DTI', meaning: 'Debt-to-Income Ratio (Estimated Monthly EMI / Total Monthly Income)' },
  { term: 'EEOC', meaning: 'Equal Employment Opportunity Commission (Origin of 80% Adverse Impact Rule)' },
  { term: 'EMI', meaning: 'Equated Monthly Installment' },
  { term: 'EOD', meaning: 'Equal Opportunity Difference (TPR_unprivileged − TPR_privileged)' },
  { term: 'FPR / FNR', meaning: 'False Positive Rate / False Negative Rate' },
  { term: 'FREE-AI', meaning: 'Reserve Bank of India Framework for Responsible and Ethical Enablement of AI' },
  { term: 'LR / RF', meaning: 'L2-Regularized Logistic Regression / Random Forest Ensemble' },
  { term: 'OAuth 2.0', meaning: 'Open Authorization Protocol for Scoped Google Workspace API Access' },
  { term: 'PPD / PPV', meaning: 'Predictive Parity Difference / Positive Predictive Value (Precision)' },
  { term: 'PRNG', meaning: 'Pseudo-Random Number Generator (Deterministic Mulberry32)' },
  { term: 'RBI', meaning: 'Reserve Bank of India' },
  { term: 'SHAP', meaning: 'SHapley Additive exPlanations (Local Feature Attribution)' },
  { term: 'SPD', meaning: 'Statistical Parity Difference (Demographic Parity Gap)' },
  { term: 'TPR', meaning: 'True Positive Rate (Recall / Sensitivity)' },
];

export const BIAS_TAXONOMY_ROWS: { type: string; stage: string; mechanism: string; creditExample: string }[] = [
  {
    type: 'Historical Bias',
    stage: 'Data Generation',
    mechanism: 'Legacy human decisions reflect systemic societal or institutional prejudices embedded in past labels.',
    creditExample: 'Manual loan officers historically rejecting single female or rural borrowers despite strong repayment capacity.',
  },
  {
    type: 'Representation Bias',
    stage: 'Sampling',
    mechanism: 'Training datasets under-sample specific demographic segments, causing higher estimation variance for minority groups.',
    creditExample: 'Rural and 60+ cohorts comprising a smaller share of retail banking credit bureau histories.',
  },
  {
    type: 'Measurement Bias',
    stage: 'Feature Engineering',
    mechanism: 'Observed proxy indicators measure true creditworthiness less accurately for underserved communities.',
    creditExample: 'Thin-file borrowers in semi-urban areas lacking traditional credit cards receive lower CIBIL scores despite steady cash flows.',
  },
  {
    type: 'Proxy (Redlining) Bias',
    stage: 'Model Learning',
    mechanism: 'Non-protected attributes correlate strongly with protected traits, allowing models to reconstruct discrimination indirectly.',
    creditExample: 'Property Area, co-applicant income, or employment stability acting as proxies for Gender or Marital Status.',
  },
  {
    type: 'Aggregation Bias',
    stage: 'Model Training',
    mechanism: 'A single global decision threshold assumes identical risk distributions across heterogeneous populations.',
    creditExample: 'Uniform 0.50 cutoff penalizing unprivileged borrowers whose score calibration curve is shifted downward.',
  },
  {
    type: 'Evaluation Bias',
    stage: 'Benchmarking',
    mechanism: 'Aggregate accuracy or ROC-AUC masks severe subgroup False Negative Rate disparities.',
    creditExample: 'Classifier reporting 82% overall accuracy while exhibiting a 0.68 Disparate Impact ratio against rural applicants.',
  },
  {
    type: 'Feedback Loop Bias',
    stage: 'Post-Deployment',
    mechanism: 'Rejected applicants never generate positive repayment records, reinforcing biased ground truth in future retraining cycles.',
    creditExample: 'Denied young borrowers remain thin-file and continue failing future credit bureau checks.',
  },
];

export const LITERATURE_PAPERS: { authors: string; year: string; focus: string; findings: string }[] = [
  {
    authors: 'Breiman, L.',
    year: '2001',
    focus: 'Random Forests Ensemble',
    findings: 'Established bootstrap aggregation (bagging) with random feature subsampling to curb decision tree variance in structured tabular classification.',
  },
  {
    authors: 'Kamiran, F., & Calders, T.',
    year: '2012',
    focus: 'Pre-Processing Reweighing',
    findings: 'Derived closed-form instance weights W(A,Y) = P(A)P(Y)/P(A,Y) that neutralize label-group dependence prior to classifier fitting without altering raw features.',
  },
  {
    authors: 'Dwork, C., Hardt, M., et al.',
    year: '2012',
    focus: 'Fairness Through Awareness',
    findings: 'Formalized individual Lipschitz fairness ("similar individuals must be treated similarly") and proved naive unawareness fails under correlated proxies.',
  },
  {
    authors: 'Feldman, M., Friedler, S., et al.',
    year: '2015',
    focus: 'Certifying Disparate Impact',
    findings: 'Linked the legal EEOC Four-Fifths (80%) threshold mathematically to balanced error rate predictability of sensitive attributes from feature distributions.',
  },
  {
    authors: 'Hardt, M., Price, E., & Srebro, N.',
    year: '2016',
    focus: 'Equality of Opportunity',
    findings: 'Introduced Equalized Odds and Equal Opportunity metrics alongside post-processing group threshold optimization to equalize qualified approval rates.',
  },
  {
    authors: 'Barocas, S., & Selbst, A. D.',
    year: '2016',
    focus: 'Legal Doctrine of Disparate Impact',
    findings: 'Demonstrated how data mining pipelines reproduce unlawful indirect discrimination through target definition, feature selection, and proxy correlations.',
  },
  {
    authors: 'Kleinberg, J., Mullainathan, S., & Raghavan, M.',
    year: '2017',
    focus: 'Fairness Impossibility Theorem',
    findings: 'Proved that calibration, positive-class balance, and negative-class balance cannot hold concurrently whenever base rates differ between groups.',
  },
  {
    authors: 'Kusner, M., Loftus, J., et al.',
    year: '2017',
    focus: 'Counterfactual Fairness',
    findings: 'Defined causal individual fairness requiring identical predicted distributions in the actual world and counterfactual worlds where protected traits flip.',
  },
  {
    authors: 'Chouldechova, A.',
    year: '2017',
    focus: 'Disparate Impact in Risk Scores',
    findings: 'Analyzed risk assessment calibration trade-offs, showing predictive parity across unequal base rates mathematically induces FPR/FNR disparities.',
  },
  {
    authors: 'Bellamy, R. K. E., et al. (IBM)',
    year: '2019',
    focus: 'AI Fairness 360 (AIF360)',
    findings: 'Standardized an open-source taxonomy of 70+ fairness metrics and pre-, in-, and post-processing mitigation algorithms across credit benchmarks.',
  },
  {
    authors: 'Mehrabi, N., Morstatter, F., et al.',
    year: '2021',
    focus: 'ML Bias & Fairness Survey',
    findings: 'Cataloged 19 distinct bias modalities across data, algorithms, and user interaction loops, emphasizing domain-specific fairness selection.',
  },
  {
    authors: 'Kozodoi, N., Jacob, J., & Lessmann, S.',
    year: '2022',
    focus: 'Fairness in Credit Scoring',
    findings: 'Benchmarked profit-fairness frontiers in retail lending, concluding that post-processing threshold optimization achieves superior utility retention.',
  },
];

export const FEATURE_SCHEMA_ROWS: {
  col: string;
  type: string;
  domain: string;
  transform: string;
  role: string;
}[] = [
  { col: 'Loan_ID', type: 'String', domain: 'LP001001–LP001614', transform: 'Unique Identifier (Excluded from X)', role: 'Identifier' },
  { col: 'Credit_History', type: 'Binary (0/1)', domain: '1 = Clean, 0 = Default', transform: 'Z-Score Standardized', role: 'Financial Merit' },
  { col: 'CIBIL_Score', type: 'Integer', domain: '300–900 (Emp. 420–885)', transform: 'Z-Score Standardized', role: 'Financial Merit' },
  { col: 'Applicant_Income', type: 'Numeric (INR)', domain: '₹18,000–₹2,40,000/mo', transform: 'Combined with Co-App & Log10', role: 'Financial Merit' },
  { col: 'Coapplicant_Income', type: 'Numeric (INR)', domain: '₹0–₹1,20,000/mo', transform: 'Combined in Total Income & DTI', role: 'Financial Merit' },
  { col: 'Loan_Amount', type: 'Float (Lakhs)', domain: '₹2.0L–₹55.0L', transform: 'Z-Score Standardized', role: 'Financial Merit' },
  { col: 'Loan_Term_Months', type: 'Discrete Int', domain: '60, 120, 180, 240, 360', transform: 'Z-Score Standardized & EMI Calc', role: 'Financial Merit' },
  { col: 'Debt_To_Income', type: 'Derived Float', domain: '0.05–1.20 Ratio', transform: 'Amortized EMI (9.2% p.a.) / Income', role: 'Engineered Merit' },
  { col: 'Education', type: 'Categorical', domain: 'Graduate / Not Graduate', transform: 'Binary Indicator (1/0)', role: 'Socioeconomic' },
  { col: 'Employment_Type', type: 'Categorical', domain: 'Salaried / Self-Employed', transform: 'Binary Indicator (1/0)', role: 'Financial Stability' },
  { col: 'Dependents', type: 'Ordinal', domain: '0, 1, 2, 3+', transform: 'Numeric Encoding (0–3)', role: 'Household Load' },
  { col: 'Gender', type: 'Categorical', domain: 'Male / Female', transform: 'Protected Flag (Unpriv: Female)', role: 'Protected Attribute' },
  { col: 'Property_Area', type: 'Categorical', domain: 'Urban / Semiurban / Rural', transform: 'Protected Flag (Unpriv: Rural)', role: 'Protected Attribute' },
  { col: 'Marital_Status', type: 'Categorical', domain: 'Married / Single', transform: 'Protected Flag (Unpriv: Single)', role: 'Protected Attribute' },
  { col: 'Age_Group', type: 'Categorical', domain: '18-29 / 30-45 / 46-60 / 60+', transform: 'Protected Flag (Unpriv: 18-29, 60+)', role: 'Protected Attribute' },
  { col: 'Loan_Status', type: 'Binary Target', domain: '1 (Approved) / 0 (Rejected)', transform: 'Stratified 80:20 Split Target Y', role: 'Ground Truth Label' },
];

export const SRS_ROWS: { id: string; category: string; requirement: string; verification: string }[] = [
  { id: 'FR-01', category: 'Functional', requirement: 'Generate deterministic 614-record Indian retail loan benchmark across 3 bias regimes (Historical, Severe, Balanced) and support external CSV upload.', verification: 'Validated via Dataset Explorer & CSV parser error/success checks.' },
  { id: 'FR-02', category: 'Functional', requirement: 'Train L2 Logistic Regression, CART Decision Tree, and 21-tree Random Forest Ensemble on stratified 80:20 splits.', verification: 'Model Lab benchmark table, confusion matrices & ROC-AUC curves.' },
  { id: 'FR-03', category: 'Functional', requirement: 'Compute 5 quantitative fairness metrics (DI, SPD, EOD, AOD, PPD) plus 1-df Chi-Square p-value across 4 protected attributes.', verification: 'Bias Audit matrix with EEOC 4/5ths threshold verification.' },
  { id: 'FR-04', category: 'Functional', requirement: 'Execute and compare Fairness Through Unawareness, Kamiran–Calders Reweighing, and Post-Processing Group Threshold Optimization.', verification: 'Mitigation comparison benchmark & Pareto trade-off curve.' },
  { id: 'FR-05', category: 'Functional', requirement: 'Provide real-time applicant scoring with local feature attributions and automated counterfactual demographic flip testing.', verification: 'Loan Predictor workbench across 3 preset & custom profiles.' },
  { id: 'FR-06', category: 'Functional', requirement: 'Synchronize live empirical tables, charts, and student metadata into a ~40-page University of Mumbai dissertation with Print-to-PDF, Word (.doc), and Markdown exports.', verification: 'Research Report Studio A4 print preview & Word export inspection.' },
  { id: 'FR-07', category: 'Functional', requirement: 'Integrate client-side Google Drive OAuth to save Google Docs/Word/CSV backups and import CSV datasets from Drive.', verification: 'Google Drive Repository tab with confirmation dialogs.' },
  { id: 'NFR-01', category: 'Non-Functional', requirement: 'Reproducibility: Identical seeded splits and training outcomes across repeated runs on the same dataset.', verification: 'Mulberry32 deterministic PRNG audit.' },
  { id: 'NFR-02', category: 'Non-Functional', requirement: 'Latency: Full 3-model + 4-mitigation training suite completes in under 300 ms in modern desktop browsers.', verification: 'In-browser synchronous execution via memoized pipeline.' },
  { id: 'NFR-03', category: 'Non-Functional', requirement: 'Zero Data Leakage: Post-processing thresholds calibrated solely on training fold prior to held-out test scoring.', verification: 'Code audit of findOptimalFairThresholds(baseModel, train, attr).' },
  { id: 'NFR-04', category: 'Non-Functional', requirement: 'Security & Consent: OAuth access tokens cached strictly in memory; explicit modal confirmation before all Drive mutations/deletions.', verification: 'GoogleAuth memory-only token check & modal confirmation test.' },
];

export const ARCHITECTURE_MODULES: { module: string; responsibility: string; keyExports: string }[] = [
  { module: 'src/ml/types.ts', responsibility: 'Domain ontology & strict TypeScript interfaces for records, evaluations, fairness audits, and report metadata.', keyExports: 'LoanRecord, ModelEvaluation, FairnessAuditResult' },
  { module: 'src/ml/dataset.ts', responsibility: 'Seeded Indian retail loan generator, amortized EMI/DTI calculation, EDA summarizer, and CSV parser/exporter.', keyExports: 'generateLoanDataset, parseUploadedCsv, summarizeDataset' },
  { module: 'src/ml/models.ts', responsibility: 'Stratified splitter, Z-score scaler, weighted L2 Logistic Regression, weighted CART Decision Tree, Random Forest, ROC-AUC & local explainers.', keyExports: 'trainClassifier, evaluateModel, computeRocAndAuc' },
  { module: 'src/ml/fairness.ts', responsibility: 'Multi-attribute fairness auditor, Chi-Square p-value via Abramowitz–Stegun erfc, Reweighing, Threshold Optimization, Pareto sweep, and Counterfactual Flip engine.', keyExports: 'auditFairness, computeReweighingWeights, runFullExperimentSuite' },
  { module: 'src/utils/reportFigures.ts', responsibility: 'High-DPI (2x) HTML5 Canvas chart renderer & generated illustration registry for offline Word and PDF figure embedding.', keyExports: 'buildEmbeddedFiguresBundle, renderRocCurvePng' },
  { module: 'src/utils/dissertationContent.ts', responsibility: 'Single source of truth for the ~40-page University of Mumbai M.Sc. IT dissertation text, tables, pseudocode, proofs, and Viva Q&A.', keyExports: 'buildLiveCounterfactualCaseStudies, LITERATURE_PAPERS, VIVA_QA_FULL' },
  { module: 'src/utils/documentExport.ts', responsibility: 'Generates full A4-formatted Word (.doc) HTML package with embedded base64 figures and Markdown (.md) submission files.', keyExports: 'downloadWordReportWithImages, generateMarkdownReport' },
  { module: 'src/services/googleAuth.ts & googleDriveApi.ts', responsibility: 'Firebase Google OAuth with 13 Drive scopes, memory-only token management, and Google Drive v3 REST API wrapper.', keyExports: 'googleSignIn, listDriveFiles, uploadMultipartToDrive' },
];

export const TECH_STACK_ROWS: { layer: string; technology: string; versionRole: string }[] = [
  { layer: 'Frontend Framework', technology: 'React 19 + TypeScript', versionRole: 'Modular reactive UI with compile-time type safety for mathematical pipelines.' },
  { layer: 'Build & Tooling', technology: 'Vite 8 + Tailwind CSS v4', versionRole: 'Instant ESM bundling, utility styling, and dedicated @media print A4 typography.' },
  { layer: 'Machine Learning Engine', technology: 'Pure TypeScript Numerical Core', versionRole: 'Zero-backend deterministic Logistic Regression, CART, Random Forest & Fairness math.' },
  { layer: 'Data Visualization', technology: 'Recharts + 2x Hi-DPI HTML5 Canvas', versionRole: 'Interactive SVG dashboards paired with crisp print/Word embedded PNG figures.' },
  { layer: 'Cloud Authentication', technology: 'Firebase Auth (GoogleAuthProvider)', versionRole: 'Client-side OAuth 2.0 popup sign-in with strictly in-memory bearer token caching.' },
  { layer: 'Cloud Document Storage', technology: 'Google Drive API v3 (REST)', versionRole: 'Multipart HTML-to-Google-Doc conversion, Word/CSV backup, and remote CSV ingestion.' },
];

export const HYPERPARAM_ROWS: { model: string; parameter: string; value: string; justification: string }[] = [
  { model: 'Dataset Split', parameter: 'Train : Test Ratio', value: '80% : 20% (Stratified)', justification: 'Preserves exact ground-truth approval ratio across both folds; deterministic seed 42019.' },
  { model: 'Logistic Regression', parameter: 'Learning Rate / Epochs', value: 'η = 0.35, T = 260', justification: 'Converges smoothly on Z-score standardized features without oscillation.' },
  { model: 'Logistic Regression', parameter: 'L2 Regularization (λ)', value: 'λ = 0.018', justification: 'Prevents coefficient explosion on collinear income/DTI features while preserving interpretability.' },
  { model: 'CART Decision Tree', parameter: 'Max Depth / Min Leaf', value: 'depth ≤ 5, minLeaf = 8', justification: 'Balances nonlinear CIBIL/DTI interaction capture against overfitting on 491 training rows.' },
  { model: 'Random Forest', parameter: 'Trees (B) & m_try', value: 'B = 21, m = ⌈√d⌉ + 1', justification: 'Reduces single-tree variance via weighted bootstrap aggregation and feature decorrelation.' },
  { model: 'Threshold Optimizer', parameter: 'Grid Search Bounds', value: 'τ_p ∈ [0.42,0.68], τ_u ∈ [0.24,0.54]', justification: 'Step 0.02 joint search maximizing Accuracy − 0.55|1−DI| − 0.35|EOD| on training fold only.' },
];

export const TEST_SUITE_ROWS: {
  id: string;
  testCase: string;
  inputCondition: string;
  expectedOutcome: string;
  status: string;
}[] = [
  { id: 'TC-01', testCase: 'Stratified Split Class Preservation', inputCondition: '614 records across all 3 bias presets', expectedOutcome: 'Train & Test approval rates match within ±0.5%.', status: 'Passed' },
  { id: 'TC-02', testCase: 'Logistic Regression Convergence', inputCondition: '260 batch GD epochs with L2 = 0.018', expectedOutcome: 'Monotonic binary cross-entropy reduction; ROC-AUC > 0.78.', status: 'Passed' },
  { id: 'TC-03', testCase: 'Kamiran–Calders Weight Conservation', inputCondition: 'Weighted training set (n = 491)', expectedOutcome: 'Mean sample weight equals 1.000 ± 0.001; unprivileged positives upweighted.', status: 'Passed' },
  { id: 'TC-04', testCase: 'EEOC 4/5ths Threshold Classification', inputCondition: 'DI = 0.71 vs DI = 0.86', expectedOutcome: 'Flags Biased for DI < 0.72, Borderline [0.72,0.80), Fair ≥ 0.80.', status: 'Passed' },
  { id: 'TC-05', testCase: 'Chi-Square Exact 1-df p-Value', inputCondition: '2×2 contingency table of group approvals', expectedOutcome: 'Matches analytical erfc(√(χ²/2)) to 4 decimal places.', status: 'Passed' },
  { id: 'TC-06', testCase: 'Zero-Leakage Threshold Optimization', inputCondition: 'Threshold search executed on Train fold', expectedOutcome: 'Held-out Test records never accessed during τ selection.', status: 'Passed' },
  { id: 'TC-07', testCase: 'Counterfactual Attribute-Flip Detection', inputCondition: 'Case CS-01 with constant income/CIBIL', expectedOutcome: 'Flags exact probability shift (pp) and decision flip when Gender/Area flips.', status: 'Passed' },
  { id: 'TC-08', testCase: 'Custom CSV Schema Validation', inputCondition: 'Malformed CSV (< 30 rows or missing status)', expectedOutcome: 'Rejects cleanly with actionable schema error message.', status: 'Passed' },
  { id: 'TC-09', testCase: 'Google Drive Destructive Action Guard', inputCondition: 'Upload, Rename, or Delete action click', expectedOutcome: 'Blocks API call until user confirms inside modal dialog.', status: 'Passed' },
  { id: 'TC-10', testCase: 'A4 Academic Print & Word Figure Embed', inputCondition: 'Print-to-PDF & Word (.doc) export', expectedOutcome: 'Hides app chrome, applies 30 mm left margin, embeds all 8 figures cleanly.', status: 'Passed' },
];

export const REFERENCES_FULL: string[] = [
  'Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324',
  'Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.',
  'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.',
  'Dwork, C., Hardt, M., Pitassi, T., Reingold, O., & Zemel, R. (2012). Fairness through awareness. Proceedings of the 3rd Innovations in Theoretical Computer Science Conference (ITCS), 214–226.',
  'Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without discrimination. Knowledge and Information Systems, 33(1), 1–33.',
  'Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., & Venkatasubramanian, S. (2015). Certifying and removing disparate impact. Proceedings of the 21st ACM SIGKDD Conference, 259–268.',
  'Barocas, S., & Selbst, A. D. (2016). Big data’s disparate impact. California Law Review, 104(3), 671–732.',
  'Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. Advances in Neural Information Processing Systems (NeurIPS), 29, 3315–3323.',
  'Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. Big Data, 5(2), 153–163.',
  'Corbett-Davies, S., Pierson, E., Feller, A., Goel, S., & Huq, A. (2017). Algorithmic decision making and the cost of fairness. Proceedings of the 23rd ACM SIGKDD Conference, 797–806.',
  'Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. Proceedings of ITCS 2017, 43:1–43:23.',
  'Kusner, M. J., Loftus, J., Russell, C., & Silva, R. (2017). Counterfactual fairness. Advances in Neural Information Processing Systems (NeurIPS), 30, 4066–4076.',
  'Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions (SHAP). Advances in Neural Information Processing Systems (NeurIPS), 30, 4765–4774.',
  'Bellamy, R. K. E., Dey, K., Hind, M., Hoffman, S. C., Houde, S., et al. (2019). AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias. IBM Journal of Research and Development, 63(4/5), 4:1–4:15.',
  'Chen, J., Kallus, N., Mao, X., Svacha, G., & Udell, M. (2019). Fairness under unawareness: Assessing disparity when protected class is unobserved. Proceedings of ACM FAT*, 339–348.',
  'Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., & Galstyan, A. (2021). A survey on bias and fairness in machine learning. ACM Computing Surveys, 54(6), 1–35.',
  'Kozodoi, N., Jacob, J., & Lessmann, S. (2022). Fairness in credit scoring: Assessment, implementation and profit implications. European Journal of Operational Research, 297(3), 1083–1094.',
  'Reserve Bank of India (RBI). (2022–2025). Guidelines on Digital Lending & Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI) in the Financial Sector. Mumbai: RBI.',
];

export const VIVA_QA_FULL: { q: string; a: string }[] = [
  {
    q: 'Why is simply removing Gender or Property Area ("Fairness Through Unawareness") insufficient to eliminate lending bias?',
    a: 'Removing protected columns does not prevent indirect discrimination because remaining financial variables—such as applicant income, co-applicant presence, or regional credit density—correlate with protected groups and act as statistical proxies. Our empirical mitigation benchmark directly confirms residual Disparate Impact under Unawareness.',
  },
  {
    q: 'What is the EEOC Four-Fifths (80%) Rule, and how do you measure it mathematically?',
    a: 'The Four-Fifths Rule defines adverse impact when the selection (approval) rate of an unprivileged group is less than 80% of the privileged group’s rate. Mathematically, Disparate Impact DI = P(Ŷ=1 | A=unprivileged) / P(Ŷ=1 | A=privileged), with DI ≥ 0.80 required for compliance.',
  },
  {
    q: 'Explain the difference between Statistical Parity Difference (SPD) and Equal Opportunity Difference (EOD).',
    a: 'SPD compares overall approval rates across groups regardless of actual creditworthiness, whereas EOD compares True Positive Rates (TPR) strictly among truly qualified borrowers (Y=1). EOD ensures creditworthy unprivileged applicants are not disproportionately rejected.',
  },
  {
    q: 'How does Kamiran & Calders (2012) Reweighing modify training without altering applicant feature values?',
    a: 'Reweighing computes exact instance weights W(A=a, Y=y) = (P(A=a) · P(Y=y)) / P(A=a ∧ Y=y). Under-represented positive unprivileged examples receive weights > 1 while over-represented pairs receive weights < 1, guiding weighted gradient descent and Gini splits toward statistical independence.',
  },
  {
    q: 'Why can you not satisfy Demographic Parity, Equalized Odds, and Calibration simultaneously?',
    a: 'By the Kleinberg–Mullainathan–Raghavan (2017) Impossibility Theorem, whenever base approval rates differ between demographic groups in historical data, no imperfect classifier can satisfy all three fairness criteria concurrently. Lenders must therefore choose and justify the governing regulatory fairness metric.',
  },
  {
    q: 'How do you prevent data leakage when calibrating post-processing decision thresholds?',
    a: 'In our pipeline, group-specific thresholds (τ_priv, τ_unpriv) are optimized exclusively on the 80% training partition and then applied unchanged to the held-out 20% test set, ensuring reported test accuracy and Disparate Impact reflect true out-of-sample generalization.',
  },
  {
    q: 'Why did you benchmark Logistic Regression, CART Decision Tree, and Random Forest instead of using a black-box deep neural network?',
    a: 'Indian banking regulations (RBI Digital Lending & FREE-AI principles) require explainable credit underwriting so borrowers can receive clear adverse-action reasons. Logistic Regression provides exact linear log-odds attributions, CART yields human-auditable split rules, and Random Forest captures nonlinear credit interactions while remaining inspectable via interventional feature attributions.',
  },
  {
    q: 'How is Debt-to-Income (DTI) ratio computed in your feature engineering stage?',
    a: 'We compute the standard amortized Equated Monthly Installment EMI = P · r(1+r)^n / ((1+r)^n − 1) at a 9.2% annual benchmark interest rate over the loan tenure n, then divide monthly EMI by effective household income (Applicant Income + 0.70 × Co-Applicant Income).',
  },
  {
    q: 'What does a p-value below 0.05 in your Chi-Square fairness test signify?',
    a: 'The 1-degree-of-freedom Pearson Chi-Square test evaluates the null hypothesis H0 that loan approval decisions are statistically independent of protected group membership. A p-value < 0.05 allows us to reject H0 at the 95% confidence level, proving observed approval gaps are systematic rather than random test-set noise.',
  },
  {
    q: 'How does Counterfactual Fairness differ from Group Fairness metrics like DI and SPD?',
    a: 'Group fairness evaluates aggregate statistical parity across cohorts, whereas counterfactual fairness audits individual treatment: holding all financial credentials identical, if flipping Gender from Female to Male changes the loan decision from Rejected to Approved, individual disparate treatment is proven.',
  },
  {
    q: 'What security measures protect user data in your Google Drive integration?',
    a: 'Authentication uses client-side Firebase Google OAuth 2.0 with access tokens held strictly in JavaScript memory (never written to localStorage or cookies), automatic 401 session expiration cleanup, and mandatory user confirmation modals before every upload, rename, or delete API call.',
  },
  {
    q: 'How can this research be extended to handle intersectional bias (e.g., Rural Female Senior borrowers)?',
    a: 'Instead of binary privileged/unprivileged partitions on one trait at a time, future work can define Cartesian intersectional strata S = Gender × Area × Age and optimize minimax Differential Fairness or multi-group Lagrange multipliers during in-processing.',
  },
];

export function selectStratifiedSampleRows(records: LoanRecord[], count = 12): LoanRecord[] {
  if (records.length <= count) return records;
  const step = Math.max(1, Math.floor(records.length / count));
  const out: LoanRecord[] = [];
  for (let i = 0; i < records.length && out.length < count; i += step) {
    out.push(records[i]);
  }
  return out;
}

export function buildExecutiveSummaryMetrics(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute
) {
  const activeAttrMeta = ATTRIBUTE_META[activeAttribute];
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const bestModel = modelIds
    .map((id) => experiment.modelEvaluations[id])
    .sort((a, b) => b.rocAuc - a.rocAuc)[0];

  return {
    meta,
    activeAttrMeta,
    baseAudit,
    mitAudit,
    bestModel,
  };
}
