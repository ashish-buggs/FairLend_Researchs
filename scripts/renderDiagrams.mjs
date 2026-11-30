import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const outDir = path.resolve(process.cwd(), 'src/assets/diagrams');
fs.mkdirSync(outDir, { recursive: true });

const html = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: "Times New Roman", Georgia, serif; }
  body { background: #ffffff; padding: 24px; display: flex; flex-direction: column; gap: 36px; align-items: flex-start; }
  .card {
    width: 960px;
    background: #f8fafc;
    border: 1.5px solid #94a3b8;
    border-radius: 10px;
    padding: 20px 24px;
  }
  .title {
    text-align: center;
    font-size: 20px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 14px;
    letter-spacing: 0.2px;
  }
</style>
</head>
<body>

<!-- 1. Figure 3.1: Research Design Flowchart -->
<div id="diag_3_1" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">FairLend Research — End-to-End Experimental Research Design</div>
  <svg viewBox="0 0 876 470" width="876" height="470" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <!-- Step 1 -->
    <rect x="68" y="8" width="740" height="58" rx="8" fill="#1e3a8a" stroke="#0f172a" stroke-width="1.3"/>
    <text x="438" y="31" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700">1. Problem Formulation &amp; Regulatory Compliance Baseline</text>
    <text x="438" y="52" text-anchor="middle" fill="#dbeafe" font-size="13">Define credit bias scope under EEOC Four-Fifths Rule (DI ≥ 0.80) &amp; RBI FREE-AI Framework</text>
    <line x1="438" y1="66" x2="438" y2="86" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
    <!-- Step 2 -->
    <rect x="68" y="88" width="740" height="58" rx="8" fill="#eff6ff" stroke="#1e3a8a" stroke-width="1.3"/>
    <text x="438" y="111" text-anchor="middle" fill="#0f172a" font-size="16" font-weight="700">2. Deterministic Dataset Synthesis &amp; Custom CSV Ingestion</text>
    <text x="438" y="132" text-anchor="middle" fill="#334155" font-size="13">614 Indian retail loan records (16 attributes, 9.2% p.a. amortized EMI &amp; DTI) + CSV parser</text>
    <line x1="438" y1="146" x2="438" y2="166" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
    <!-- Step 3 -->
    <rect x="68" y="168" width="740" height="58" rx="8" fill="#eff6ff" stroke="#1e3a8a" stroke-width="1.3"/>
    <text x="438" y="191" text-anchor="middle" fill="#0f172a" font-size="16" font-weight="700">3. Stratified 80:20 Split &amp; Multi-Classifier Training</text>
    <text x="438" y="212" text-anchor="middle" fill="#334155" font-size="13">Seeded Mulberry32 split (492 Train / 122 Test) → L2 Logistic Regression, CART &amp; 21-Tree Random Forest</text>
    <line x1="438" y1="226" x2="438" y2="246" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
    <!-- Step 4 -->
    <rect x="68" y="248" width="740" height="58" rx="8" fill="#fef3c7" stroke="#b45309" stroke-width="1.3"/>
    <text x="438" y="271" text-anchor="middle" fill="#78350f" font-size="16" font-weight="700">4. Multi-Attribute Quantitative Algorithmic Fairness Auditing</text>
    <text x="438" y="292" text-anchor="middle" fill="#78350f" font-size="13">Evaluate DI, SPD, EOD, AOD, PPD &amp; 1-df Chi-Square p-value across Gender, Area, Marital Status, Age</text>
    <line x1="438" y1="306" x2="438" y2="326" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
    <!-- Step 5 -->
    <rect x="68" y="328" width="740" height="58" rx="8" fill="#ecfdf5" stroke="#047857" stroke-width="1.3"/>
    <text x="438" y="351" text-anchor="middle" fill="#064e3b" font-size="16" font-weight="700">5. Pre-Processing &amp; Zero-Leakage Post-Processing Mitigation</text>
    <text x="438" y="372" text-anchor="middle" fill="#065f46" font-size="13">Benchmark Unawareness, Kamiran–Calders Reweighing &amp; Train-Calibrated Group Threshold Optimization</text>
    <line x1="438" y1="386" x2="438" y2="406" stroke="#334155" stroke-width="2" marker-end="url(#arr)"/>
    <!-- Step 6 -->
    <rect x="68" y="408" width="740" height="56" rx="8" fill="#1e3a8a" stroke="#0f172a" stroke-width="1.3"/>
    <text x="438" y="431" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700">6. Counterfactual Attribute-Flip Audit &amp; Empirical Evaluation</text>
    <text x="438" y="451" text-anchor="middle" fill="#dbeafe" font-size="13">Verify individual decision invariance, ROC-AUC retention &amp; Accuracy–Fairness Pareto frontier</text>
  </svg>
</div>

<!-- 2. Figure 4.1: Development Environment & Toolchain Hub -->
<div id="diag_4_1" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">FairLend Research — Development Environment &amp; Zero-Backend Toolchain</div>
  <svg viewBox="0 0 876 310" width="876" height="310" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <!-- Spokes -->
    <line x1="255" y1="70" x2="355" y2="125" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="438" y1="76" x2="438" y2="118" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="621" y1="70" x2="521" y2="125" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="265" y1="155" x2="328" y2="155" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="611" y1="155" x2="548" y2="155" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="255" y1="240" x2="355" y2="185" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="438" y1="234" x2="438" y2="192" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>
    <line x1="621" y1="240" x2="521" y2="185" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr2)"/>

    <!-- Top Row -->
    <rect x="20" y="14" width="245" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="142" y="38" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">React 19 + TypeScript</text>
    <text x="142" y="58" text-anchor="middle" fill="#475569" font-size="13">Strict Type-Safe Modular UI</text>

    <rect x="315" y="14" width="246" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="438" y="38" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">Vite 8 Build &amp; ESM</text>
    <text x="438" y="58" text-anchor="middle" fill="#475569" font-size="13">Fast Zero-Config Bundling</text>

    <rect x="611" y="14" width="245" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="733" y="38" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">Tailwind CSS v4</text>
    <text x="733" y="58" text-anchor="middle" fill="#475569" font-size="13">Clean Responsive Styling</text>

    <!-- Middle Row -->
    <rect x="20" y="124" width="245" height="62" rx="7" fill="#eff6ff" stroke="#1e3a8a" stroke-width="1.4"/>
    <text x="142" y="148" text-anchor="middle" fill="#1e3a8a" font-size="15" font-weight="700">Pure TS ML Core</text>
    <text x="142" y="168" text-anchor="middle" fill="#334155" font-size="13">LR, Weighted CART &amp; RF (21 Trees)</text>

    <rect x="330" y="120" width="216" height="70" rx="10" fill="#1e3a8a" stroke="#0f172a" stroke-width="1.8"/>
    <text x="438" y="150" text-anchor="middle" fill="#ffffff" font-size="17" font-weight="700">FairLend Research</text>
    <text x="438" y="172" text-anchor="middle" fill="#dbeafe" font-size="13">Client-Side Workbench</text>

    <rect x="611" y="124" width="245" height="62" rx="7" fill="#ecfdf5" stroke="#047857" stroke-width="1.4"/>
    <text x="733" y="148" text-anchor="middle" fill="#065f46" font-size="15" font-weight="700">Fairness Math Engine</text>
    <text x="733" y="168" text-anchor="middle" fill="#334155" font-size="13">DI, SPD, EOD, AOD, Chi-Square</text>

    <!-- Bottom Row -->
    <rect x="20" y="234" width="245" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="142" y="258" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">Recharts SVG Engine</text>
    <text x="142" y="278" text-anchor="middle" fill="#475569" font-size="13">ROC Curves &amp; Parity Bar Charts</text>

    <rect x="315" y="234" width="246" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="438" y="258" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">Mulberry32 PRNG</text>
    <text x="438" y="278" text-anchor="middle" fill="#475569" font-size="13">100% Deterministic Seeds</text>

    <rect x="611" y="234" width="245" height="62" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
    <text x="733" y="258" text-anchor="middle" fill="#0f172a" font-size="15" font-weight="700">Zero-Backend Privacy</text>
    <text x="733" y="278" text-anchor="middle" fill="#475569" font-size="13">No PII Leaves Browser Memory</text>
  </svg>
</div>

<!-- 3. Figure 4.2: Four-Workspace User Interface Workflow -->
<div id="diag_4_2" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">FairLend Research — Four-Workspace End-User Workflow Architecture</div>
  <svg viewBox="0 0 876 268" width="876" height="268" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <rect x="18" y="8" width="840" height="44" rx="7" fill="#0f172a"/>
    <text x="438" y="36" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700">FairLend Research Navigation Shell (Sidebar + Breadcrumb Header — In-Browser Execution &lt; 180 ms)</text>

    <!-- Arrows down -->
    <line x1="118" y1="52" x2="118" y2="82" stroke="#334155" stroke-width="2" marker-end="url(#arr3)"/>
    <line x1="331" y1="52" x2="331" y2="82" stroke="#334155" stroke-width="2" marker-end="url(#arr3)"/>
    <line x1="544" y1="52" x2="544" y2="82" stroke="#334155" stroke-width="2" marker-end="url(#arr3)"/>
    <line x1="757" y1="52" x2="757" y2="82" stroke="#334155" stroke-width="2" marker-end="url(#arr3)"/>

    <!-- Card 1 -->
    <rect x="18" y="84" width="200" height="172" rx="7" fill="#ffffff" stroke="#1e40af" stroke-width="1.5"/>
    <rect x="18" y="84" width="200" height="36" rx="7" fill="#1e40af"/>
    <text x="118" y="107" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">1. Loan Predictor</text>
    <text x="118" y="138" text-anchor="middle" fill="#1e40af" font-size="12" font-style="italic">Default Top Workspace</text>
    <text x="30" y="162" fill="#1e293b" font-size="12.5">• Financial &amp; CIBIL Inputs</text>
    <text x="30" y="183" fill="#1e293b" font-size="12.5">• EMI (9.2%) &amp; DTI Ratio</text>
    <text x="30" y="204" fill="#1e293b" font-size="12.5">• Baseline vs. Fair Verdict</text>
    <text x="30" y="225" fill="#1e293b" font-size="12.5">• Local Feature Drivers</text>
    <text x="30" y="246" fill="#1e293b" font-size="12.5">• 4-Trait Flip Audit Table</text>

    <!-- Card 2 -->
    <rect x="231" y="84" width="200" height="172" rx="7" fill="#ffffff" stroke="#b45309" stroke-width="1.5"/>
    <rect x="231" y="84" width="200" height="36" rx="7" fill="#b45309"/>
    <text x="331" y="107" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">2. Bias Audit</text>
    <text x="331" y="138" text-anchor="middle" fill="#b45309" font-size="12" font-style="italic">Simplified Fairness View</text>
    <text x="243" y="162" fill="#1e293b" font-size="12.5">• 4 Protected Trait Tabs</text>
    <text x="243" y="183" fill="#1e293b" font-size="12.5">• Classifier Dropdown</text>
    <text x="243" y="204" fill="#1e293b" font-size="12.5">• Subgroup Approval Bars</text>
    <text x="243" y="225" fill="#1e293b" font-size="12.5">• Mitigation Switcher</text>
    <text x="243" y="246" fill="#1e293b" font-size="12.5">• All-Attributes Overview</text>

    <!-- Card 3 -->
    <rect x="444" y="84" width="200" height="172" rx="7" fill="#ffffff" stroke="#047857" stroke-width="1.5"/>
    <rect x="444" y="84" width="200" height="36" rx="7" fill="#047857"/>
    <text x="544" y="107" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">3. Model Lab</text>
    <text x="544" y="138" text-anchor="middle" fill="#047857" font-size="12" font-style="italic">Classifier Benchmarks</text>
    <text x="456" y="162" fill="#1e293b" font-size="12.5">• LR vs. CART vs. RF Grid</text>
    <text x="456" y="183" fill="#1e293b" font-size="12.5">• Accuracy, Prec., Recall</text>
    <text x="456" y="204" fill="#1e293b" font-size="12.5">• F1-Score &amp; ROC-AUC</text>
    <text x="456" y="225" fill="#1e293b" font-size="12.5">• Multi-Model ROC Plot</text>
    <text x="456" y="246" fill="#1e293b" font-size="12.5">• Top Feature Drivers</text>

    <!-- Card 4 -->
    <rect x="657" y="84" width="200" height="172" rx="7" fill="#ffffff" stroke="#6d28d9" stroke-width="1.5"/>
    <rect x="657" y="84" width="200" height="36" rx="7" fill="#6d28d9"/>
    <text x="757" y="107" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">4. Dataset &amp; CSV</text>
    <text x="757" y="138" text-anchor="middle" fill="#6d28d9" font-size="12" font-style="italic">Data &amp; External Upload</text>
    <text x="669" y="162" fill="#1e293b" font-size="12.5">• Portfolio KPI Cards</text>
    <text x="669" y="183" fill="#1e293b" font-size="12.5">• CIBIL &amp; Demographic Bars</text>
    <text x="669" y="204" fill="#1e293b" font-size="12.5">• Search &amp; Trait Filters</text>
    <text x="669" y="225" fill="#1e293b" font-size="12.5">• 614-Row Loan Ledger</text>
    <text x="669" y="246" fill="#1e293b" font-size="12.5">• Custom CSV Import/Export</text>
  </svg>
</div>

<!-- 4. Figure 4.3: On-Device ML & Fairness Pipeline -->
<div id="diag_4_3" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">Deterministic On-Device ML Training, Bias Auditing &amp; Counterfactual Pipeline</div>
  <svg viewBox="0 0 876 196" width="876" height="196" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e3a8a"/>
      </marker>
    </defs>
    <!-- 5 horizontal boxes -->
    <g>
      <rect x="8" y="16" width="154" height="164" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
      <rect x="8" y="16" width="154" height="32" rx="7" fill="#1e3a8a"/>
      <text x="85" y="37" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">Stage 1: Ingest</text>
      <text x="85" y="68" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="700">Data &amp; EMI/DTI</text>
      <text x="85" y="94" text-anchor="middle" fill="#475569" font-size="12">614 Rows / CSV</text>
      <text x="85" y="116" text-anchor="middle" fill="#475569" font-size="12">9.2% p.a. EMI</text>
      <text x="85" y="138" text-anchor="middle" fill="#475569" font-size="12">Log10 Income</text>
      <text x="85" y="160" text-anchor="middle" fill="#475569" font-size="12">Z-Score Scaling</text>
    </g>
    <line x1="162" y1="98" x2="182" y2="98" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arr4)"/>

    <g>
      <rect x="184" y="16" width="154" height="164" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
      <rect x="184" y="16" width="154" height="32" rx="7" fill="#1e3a8a"/>
      <text x="261" y="37" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">Stage 2: Split</text>
      <text x="261" y="68" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="700">Stratified 80:20</text>
      <text x="261" y="94" text-anchor="middle" fill="#475569" font-size="12">Seed 42019</text>
      <text x="261" y="116" text-anchor="middle" fill="#475569" font-size="12">492 Train Rows</text>
      <text x="261" y="138" text-anchor="middle" fill="#475569" font-size="12">122 Test Rows</text>
      <text x="261" y="160" text-anchor="middle" fill="#475569" font-size="12">Zero Test Leakage</text>
    </g>
    <line x1="338" y1="98" x2="358" y2="98" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arr4)"/>

    <g>
      <rect x="360" y="16" width="154" height="164" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
      <rect x="360" y="16" width="154" height="32" rx="7" fill="#1e3a8a"/>
      <text x="437" y="37" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">Stage 3: Train</text>
      <text x="437" y="68" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="700">3 Classifiers</text>
      <text x="437" y="94" text-anchor="middle" fill="#475569" font-size="12">L2 Logistic Reg.</text>
      <text x="437" y="116" text-anchor="middle" fill="#475569" font-size="12">Weighted CART</text>
      <text x="437" y="138" text-anchor="middle" fill="#475569" font-size="12">21-Tree Forest</text>
      <text x="437" y="160" text-anchor="middle" fill="#475569" font-size="12">ROC-AUC &amp; F1</text>
    </g>
    <line x1="514" y1="98" x2="534" y2="98" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arr4)"/>

    <g>
      <rect x="536" y="16" width="154" height="164" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
      <rect x="536" y="16" width="154" height="32" rx="7" fill="#1e3a8a"/>
      <text x="613" y="37" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">Stage 4: Audit</text>
      <text x="613" y="68" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="700">Bias &amp; Mitigate</text>
      <text x="613" y="94" text-anchor="middle" fill="#475569" font-size="12">DI, SPD, EOD, p</text>
      <text x="613" y="116" text-anchor="middle" fill="#475569" font-size="12">Unawareness</text>
      <text x="613" y="138" text-anchor="middle" fill="#475569" font-size="12">Reweighing W(A,Y)</text>
      <text x="613" y="160" text-anchor="middle" fill="#475569" font-size="12">Train Thresholds</text>
    </g>
    <line x1="690" y1="98" x2="710" y2="98" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arr4)"/>

    <g>
      <rect x="712" y="16" width="154" height="164" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
      <rect x="712" y="16" width="154" height="32" rx="7" fill="#047857"/>
      <text x="789" y="37" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">Stage 5: Score</text>
      <text x="789" y="68" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="700">Live Inference</text>
      <text x="789" y="94" text-anchor="middle" fill="#475569" font-size="12">Baseline vs. Fair</text>
      <text x="789" y="116" text-anchor="middle" fill="#475569" font-size="12">Local Attribution</text>
      <text x="789" y="138" text-anchor="middle" fill="#475569" font-size="12">4-Trait Flips</text>
      <text x="789" y="160" text-anchor="middle" fill="#475569" font-size="12">Latency &lt; 10 ms</text>
    </g>
  </svg>
</div>

<!-- 5. Figure 4.4: Fairness Metrics & Mitigation Taxonomy -->
<div id="diag_4_4" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">FairLend Research — Five-Branch Algorithmic Fairness &amp; Mitigation Taxonomy</div>
  <svg viewBox="0 0 876 265" width="876" height="265" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <rect x="248" y="8" width="380" height="44" rx="8" fill="#1e3a8a"/>
    <text x="438" y="36" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700">FairLend Fairness Engine (src/ml/fairness.ts)</text>

    <line x1="438" y1="52" x2="438" y2="74" stroke="#334155" stroke-width="1.8"/>
    <line x1="88" y1="74" x2="788" y2="74" stroke="#334155" stroke-width="1.8"/>
    <line x1="88" y1="74" x2="88" y2="96" stroke="#334155" stroke-width="1.8" marker-end="url(#arr5)"/>
    <line x1="263" y1="74" x2="263" y2="96" stroke="#334155" stroke-width="1.8" marker-end="url(#arr5)"/>
    <line x1="438" y1="74" x2="438" y2="96" stroke="#334155" stroke-width="1.8" marker-end="url(#arr5)"/>
    <line x1="613" y1="74" x2="613" y2="96" stroke="#334155" stroke-width="1.8" marker-end="url(#arr5)"/>
    <line x1="788" y1="74" x2="788" y2="96" stroke="#334155" stroke-width="1.8" marker-end="url(#arr5)"/>

    <!-- 5 branches -->
    <rect x="10" y="98" width="156" height="154" rx="7" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>
    <rect x="10" y="98" width="156" height="32" rx="7" fill="#2563eb"/>
    <text x="88" y="119" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">1. Group Parity</text>
    <text x="88" y="152" text-anchor="middle" fill="#1e293b" font-size="12.5">Disparate Impact</text>
    <text x="88" y="172" text-anchor="middle" fill="#475569" font-size="12">(EEOC DI ≥ 0.80)</text>
    <text x="88" y="202" text-anchor="middle" fill="#1e293b" font-size="12.5">Statistical Parity</text>
    <text x="88" y="222" text-anchor="middle" fill="#475569" font-size="12">(|SPD| ≤ 0.10)</text>

    <rect x="185" y="98" width="156" height="154" rx="7" fill="#ffffff" stroke="#0d9488" stroke-width="1.4"/>
    <rect x="185" y="98" width="156" height="32" rx="7" fill="#0d9488"/>
    <text x="263" y="119" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">2. Error Parity</text>
    <text x="263" y="152" text-anchor="middle" fill="#1e293b" font-size="12.5">Equal Opportunity</text>
    <text x="263" y="172" text-anchor="middle" fill="#475569" font-size="12">(TPR Subgroup Gap)</text>
    <text x="263" y="202" text-anchor="middle" fill="#1e293b" font-size="12.5">Average Odds &amp;</text>
    <text x="263" y="222" text-anchor="middle" fill="#475569" font-size="12">Predictive Parity</text>

    <rect x="360" y="98" width="156" height="154" rx="7" fill="#ffffff" stroke="#b45309" stroke-width="1.4"/>
    <rect x="360" y="98" width="156" height="32" rx="7" fill="#b45309"/>
    <text x="438" y="119" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">3. Stat. Testing</text>
    <text x="438" y="152" text-anchor="middle" fill="#1e293b" font-size="12.5">2×2 Contingency</text>
    <text x="438" y="172" text-anchor="middle" fill="#475569" font-size="12">Pearson Chi-Square</text>
    <text x="438" y="202" text-anchor="middle" fill="#1e293b" font-size="12.5">Exact 1-df erfc</text>
    <text x="438" y="222" text-anchor="middle" fill="#475569" font-size="12">(α = 0.05 p-Value)</text>

    <rect x="535" y="98" width="156" height="154" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
    <rect x="535" y="98" width="156" height="32" rx="7" fill="#7c3aed"/>
    <text x="613" y="119" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">4. Pre-Processing</text>
    <text x="613" y="152" text-anchor="middle" fill="#1e293b" font-size="12.5">Unawareness</text>
    <text x="613" y="172" text-anchor="middle" fill="#475569" font-size="12">(Drop Protected)</text>
    <text x="613" y="202" text-anchor="middle" fill="#1e293b" font-size="12.5">Kamiran–Calders</text>
    <text x="613" y="222" text-anchor="middle" fill="#475569" font-size="12">Reweighing W(A,Y)</text>

    <rect x="710" y="98" width="156" height="154" rx="7" fill="#ffffff" stroke="#be185d" stroke-width="1.4"/>
    <rect x="710" y="98" width="156" height="32" rx="7" fill="#be185d"/>
    <text x="788" y="119" text-anchor="middle" fill="#ffffff" font-size="13.5" font-weight="700">5. Post-Processing</text>
    <text x="788" y="152" text-anchor="middle" fill="#1e293b" font-size="12.5">Group Threshold</text>
    <text x="788" y="172" text-anchor="middle" fill="#475569" font-size="12">224-Point Grid (Train)</text>
    <text x="788" y="202" text-anchor="middle" fill="#1e293b" font-size="12.5">Counterfactual</text>
    <text x="788" y="222" text-anchor="middle" fill="#475569" font-size="12">4-Trait Flip Check</text>
  </svg>
</div>

<!-- 6. Figure 5.1: Objectives -> Findings -> Contribution -->
<div id="diag_5_1" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">From Research Objectives to Empirical Findings to Scholarly Contribution</div>
  <svg viewBox="0 0 876 315" width="876" height="315" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr6" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <!-- Column Headers -->
    <rect x="10" y="8" width="262" height="34" rx="6" fill="#1e3a8a"/>
    <text x="141" y="30" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">Research Objective</text>
    <rect x="307" y="8" width="262" height="34" rx="6" fill="#b45309"/>
    <text x="438" y="30" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">Empirical Key Finding</text>
    <rect x="604" y="8" width="262" height="34" rx="6" fill="#047857"/>
    <text x="735" y="30" text-anchor="middle" fill="#ffffff" font-size="14" font-weight="700">Contribution</text>

    <!-- Row 1 -->
    <rect x="10" y="54" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="141" y="76" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">1. Interpretable Credit Models</text>
    <text x="141" y="95" text-anchor="middle" fill="#475569" font-size="12">Benchmark LR, CART &amp; RF in TS</text>
    <line x1="272" y1="81" x2="305" y2="81" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="307" y="54" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="438" y="76" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">90.2% Acc. / 0.901 ROC-AUC</text>
    <text x="438" y="95" text-anchor="middle" fill="#475569" font-size="12">LR &amp; RF (0.857 AUC) lead test fold</text>
    <line x1="569" y1="81" x2="602" y2="81" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="604" y="54" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="735" y="76" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">Zero-Backend ML Suite</text>
    <text x="735" y="95" text-anchor="middle" fill="#475569" font-size="12">Executes deterministically in &lt;180 ms</text>

    <!-- Row 2 -->
    <rect x="10" y="120" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="141" y="142" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">2. Multi-Attribute Bias Audit</text>
    <text x="141" y="161" text-anchor="middle" fill="#475569" font-size="12">Audit Gender, Area, Marital, Age</text>
    <line x1="272" y1="147" x2="305" y2="147" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="307" y="120" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="438" y="142" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">13.2 pp – 17.3 pp Gaps Exposed</text>
    <text x="438" y="161" text-anchor="middle" fill="#475569" font-size="12">Marital DI = 0.805 (Biased, p &lt; 0.05)</text>
    <line x1="569" y1="147" x2="602" y2="147" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="604" y="120" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="735" y="142" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">Unified 5-Metric Auditor</text>
    <text x="735" y="161" text-anchor="middle" fill="#475569" font-size="12">DI, SPD, EOD, AOD, PPD + 1-df Chi²</text>

    <!-- Row 3 -->
    <rect x="10" y="186" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="141" y="208" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">3. Zero-Leakage Mitigation</text>
    <text x="141" y="227" text-anchor="middle" fill="#475569" font-size="12">Compare Pre- vs. Post-Processing</text>
    <line x1="272" y1="213" x2="305" y2="213" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="307" y="186" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="438" y="208" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">Gender DI: 0.848 → 0.909 (Fair)</text>
    <text x="438" y="227" text-anchor="middle" fill="#475569" font-size="12">Retains 88.5% – 89.3% test accuracy</text>
    <line x1="569" y1="213" x2="602" y2="213" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="604" y="186" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="735" y="208" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">Train-Calibrated Cutoffs</text>
    <text x="735" y="227" text-anchor="middle" fill="#475569" font-size="12">Proves fairness without test leakage</text>

    <!-- Row 4 -->
    <rect x="10" y="252" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="141" y="274" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">4. Individual Explainability</text>
    <text x="141" y="293" text-anchor="middle" fill="#475569" font-size="12">Local Drivers &amp; Counterfactuals</text>
    <line x1="272" y1="279" x2="305" y2="279" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="307" y="252" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="438" y="274" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">Case 1 Flips Corrected Live</text>
    <text x="438" y="293" text-anchor="middle" fill="#475569" font-size="12">Baseline Rejected → Mitigated Approved</text>
    <line x1="569" y1="279" x2="602" y2="279" stroke="#334155" stroke-width="1.8" marker-end="url(#arr6)"/>
    <rect x="604" y="252" width="262" height="54" rx="6" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
    <text x="735" y="274" text-anchor="middle" fill="#0f172a" font-size="12.5" font-weight="700">RBI FREE-AI Readiness</text>
    <text x="735" y="293" text-anchor="middle" fill="#475569" font-size="12">Transparent adverse-action workbench</text>
  </svg>
</div>

<!-- 7. Figure 5.2: Phased Future Roadmap -->
<div id="diag_5_2" class="card" style="width:920px; padding:18px 22px;">
  <div class="title">Phased Continuity &amp; Future Research Roadmap for FairLend Research</div>
  <svg viewBox="0 0 876 215" width="876" height="215" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr7" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <!-- Near-Term -->
    <rect x="12" y="14" width="260" height="186" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.5"/>
    <rect x="12" y="14" width="260" height="36" rx="8" fill="#2563eb"/>
    <text x="142" y="37" text-anchor="middle" fill="#ffffff" font-size="14.5" font-weight="700">Near-Term (0 – 6 Months)</text>
    <text x="26" y="76" fill="#1e293b" font-size="13">• Add Gradient Boosted Trees</text>
    <text x="26" y="104" fill="#1e293b" font-size="13">• Intersectional Gender × Area</text>
    <text x="26" y="132" fill="#1e293b" font-size="13">• Exportable JSON Audit Logs</text>
    <text x="26" y="160" fill="#1e293b" font-size="13">• Automated CI Regression Suite</text>

    <line x1="272" y1="107" x2="306" y2="107" stroke="#334155" stroke-width="2.2" marker-end="url(#arr7)"/>

    <!-- Mid-Term -->
    <rect x="308" y="14" width="260" height="186" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.5"/>
    <rect x="308" y="14" width="260" height="36" rx="8" fill="#0d9488"/>
    <text x="438" y="37" text-anchor="middle" fill="#ffffff" font-size="14.5" font-weight="700">Mid-Term (6 – 12 Months)</text>
    <text x="322" y="76" fill="#1e293b" font-size="13">• Causal Structural DAG Audits</text>
    <text x="322" y="104" fill="#1e293b" font-size="13">• In-Processing Fair Constraints</text>
    <text x="322" y="132" fill="#1e293b" font-size="13">• WebWorker Large-CSV Engine</text>
    <text x="322" y="160" fill="#1e293b" font-size="13">• Multilingual Adverse Notices</text>

    <line x1="568" y1="107" x2="602" y2="107" stroke="#334155" stroke-width="2.2" marker-end="url(#arr7)"/>

    <!-- Long-Term -->
    <rect x="604" y="14" width="260" height="186" rx="8" fill="#ffffff" stroke="#6d28d9" stroke-width="1.5"/>
    <rect x="604" y="14" width="260" height="36" rx="8" fill="#6d28d9"/>
    <text x="734" y="37" text-anchor="middle" fill="#ffffff" font-size="14.5" font-weight="700">Long-Term (12+ Months)</text>
    <text x="618" y="76" fill="#1e293b" font-size="13">• Live Bureau &amp; Core Bank APIs</text>
    <text x="618" y="104" fill="#1e293b" font-size="13">• Continuous Drift Monitoring</text>
    <text x="618" y="132" fill="#1e293b" font-size="13">• RBI FREE-AI Compliance Pack</text>
    <text x="618" y="160" fill="#1e293b" font-size="13">• Federated Cross-Lender Audits</text>
  </svg>
</div>

</body>
</html>`;

const htmlPath = path.resolve(process.cwd(), 'public/_diagrams_render.html');
fs.writeFileSync(htmlPath, html, 'utf8');
console.log('Wrote diagram HTML to', htmlPath);
