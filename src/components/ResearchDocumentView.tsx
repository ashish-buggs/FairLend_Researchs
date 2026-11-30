import React, { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  FileCode,
  FileText,
  Printer,
  UploadCloud,
} from 'lucide-react';
import {
  DatasetSummary,
  LoanRecord,
  ModelId,
  SensitiveAttribute,
  StudentReportMeta,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';
import {
  downloadWordReportWithImages,
  generateMarkdownReport,
  triggerFileDownload,
} from '../utils/documentExport';
import { downloadPdfReportWithImages } from '../utils/pdfExport';
import {
  REPORT_STATIC_IMAGES,
  renderFeatureImportancePng,
  renderRocCurvePng,
  renderSubgroupDisparityPng,
  renderTradeoffCurvePng,
} from '../utils/reportFigures';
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
} from '../utils/dissertationContent';

interface ResearchDocumentViewProps {
  meta: StudentReportMeta;
  onUpdateMeta: (next: StudentReportMeta) => void;
  records: LoanRecord[];
  summary: DatasetSummary;
  experiment: FullExperimentBundle;
  activeAttribute: SensitiveAttribute;
  onOpenDrive?: () => void;
}

const MODEL_IDS: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
const ATTRS: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function signed(v: number): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
}

interface ReportFigureFrameProps {
  src: string;
  alt: string;
  caption: string;
  aspectClass?: string;
}

const ReportFigureFrame: React.FC<ReportFigureFrameProps> = ({
  src,
  alt,
  caption,
  aspectClass = 'aspect-video',
}) => {
  const [failed, setFailed] = useState(false);

  return (
    <figure className="print-avoid-break my-5 border border-slate-200 rounded-md bg-white overflow-hidden">
      <div className="bg-white p-3 flex items-center justify-center">
        {failed ? (
          <div
            className={`w-full ${aspectClass} bg-slate-50 border border-dashed border-slate-300 rounded flex flex-col items-center justify-center p-6 text-center`}
          >
            <p className="text-xs font-semibold text-slate-700">{caption}</p>
            <p className="text-[11px] text-slate-500 mt-1">
              Visual figure unavailable in offline preview
            </p>
          </div>
        ) : (
          <img
            src={src}
            alt={alt}
            referrerPolicy="no-referrer"
            onError={() => setFailed(true)}
            className="w-full h-auto max-h-[380px] object-contain"
          />
        )}
      </div>
      <figcaption className="px-4 py-2.5 bg-slate-50/70 border-t border-slate-200 text-xs text-slate-600 text-center italic">
        {caption}
      </figcaption>
    </figure>
  );
};

export const ResearchDocumentView: React.FC<ResearchDocumentViewProps> = ({
  meta,
  onUpdateMeta,
  records,
  summary,
  experiment,
  activeAttribute,
  onOpenDrive,
}) => {
  const [showMetaEditor, setShowMetaEditor] = useState(false);
  const [includeVivaInPrint, setIncludeVivaInPrint] = useState(true);
  const [printPreviewMode, setPrintPreviewMode] = useState(false);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [exportingWord, setExportingWord] = useState(false);

  const activeAttrMeta = ATTRIBUTE_META[activeAttribute];
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const cm = experiment.activeBaselineEval.confusionMatrix;

  const liveChartImages = useMemo(
    () => ({
      roc: renderRocCurvePng(experiment),
      importance: renderFeatureImportancePng(experiment),
      disparity: renderSubgroupDisparityPng(experiment, activeAttribute),
      tradeoff: renderTradeoffCurvePng(experiment, activeAttribute),
    }),
    [experiment, activeAttribute]
  );

  const caseStudies = useMemo(
    () => buildLiveCounterfactualCaseStudies(experiment, activeAttribute),
    [experiment, activeAttribute]
  );

  const sampleRecords = useMemo(() => selectStratifiedSampleRows(records, 12), [records]);

  const handleExportPdf = async () => {
    setExportingPdf(true);
    try {
      await downloadPdfReportWithImages(meta, summary, experiment, activeAttribute, records, {
        includeViva: includeVivaInPrint,
      });
    } finally {
      setExportingPdf(false);
    }
  };

  const handleDownloadWord = async () => {
    setExportingWord(true);
    try {
      await downloadWordReportWithImages(meta, summary, experiment, activeAttribute, records);
    } finally {
      setExportingWord(false);
    }
  };

  const handleDownloadMarkdown = () => {
    const md = generateMarkdownReport(meta, summary, experiment, activeAttribute, records);
    triggerFileDownload(
      md,
      `MScIT_Sem3_Research_Project_${meta.studentName.replace(/\s+/g, '_')}.md`,
      'text/markdown;charset=utf-8'
    );
  };

  const handlePrintPdf = () => {
    const previousTitle = document.title;
    const safeStudent = meta.studentName.trim().replace(/\s+/g, '_') || 'Student';
    document.title = `MScIT_Sem3_Research_Project_${safeStudent}`;

    const restoreTitle = () => {
      document.title = previousTitle;
      window.removeEventListener('afterprint', restoreTitle);
    };
    window.addEventListener('afterprint', restoreTitle);

    window.print();

    window.setTimeout(() => {
      document.title = previousTitle;
      window.removeEventListener('afterprint', restoreTitle);
    }, 2000);
  };

  const updateMetaField = <K extends keyof StudentReportMeta>(
    key: K,
    value: StudentReportMeta[K]
  ) => {
    onUpdateMeta({ ...meta, [key]: value });
  };

  return (
    <div className="space-y-6">
      {/* Control Header (Hidden during Print) */}
      <div className="no-print border-b border-slate-200 pb-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1">
            <p className="text-xs font-medium text-slate-500">
              University of Mumbai <span aria-hidden="true">·</span> M.Sc. (IT) Semester III Full Dissertation (~40 Pages A4)
            </p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Research Project Dissertation Studio
            </h1>
            <p className="text-sm text-slate-600 max-w-3xl leading-relaxed">
              Full-length ~40-page University of Mumbai submission draft comprising 8 Chapters, Front Matter, 18 formal tables, 8 embedded figures, 3 algorithmic pseudocode listings, live counterfactual case studies, 18 references, and 3 appendices—ready for A4 Print to PDF, Word (.doc), or Google Docs export.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              disabled={exportingPdf}
              onClick={() => void handleExportPdf()}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              {exportingPdf ? 'Generating PDF...' : 'Export PDF (.pdf)'}
            </button>
            <button
              type="button"
              onClick={handlePrintPdf}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Printer className="w-3.5 h-3.5" />
              Print Dialog
            </button>
            <button
              type="button"
              onClick={() => setPrintPreviewMode((v) => !v)}
              className={`inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                printPreviewMode
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-800 border-slate-300 hover:bg-slate-50'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              {printPreviewMode ? 'Exit Print Preview' : 'Print Layout Preview'}
            </button>
            <button
              type="button"
              disabled={exportingWord}
              onClick={handleDownloadWord}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5" />
              {exportingWord ? 'Embedding Figures...' : 'Download Word (.doc)'}
            </button>
            <button
              type="button"
              onClick={handleDownloadMarkdown}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FileCode className="w-3.5 h-3.5" />
              Markdown
            </button>
            {onOpenDrive && (
              <button
                type="button"
                onClick={onOpenDrive}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <UploadCloud className="w-3.5 h-3.5" />
                Save to Drive
              </button>
            )}
          </div>
        </div>

        {/* Collapsible Student Details Personalization Form */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <button
            type="button"
            onClick={() => setShowMetaEditor((s) => !s)}
            className="w-full px-5 py-3.5 flex items-center justify-between text-left hover:bg-slate-50 transition-colors cursor-pointer"
          >
            <div>
              <span className="text-sm font-semibold text-slate-900">
                Personalize Cover Page, Certificate &amp; University Metadata
              </span>
              <span className="text-xs text-slate-500 ml-3">
                {meta.studentName} · {meta.seatNumber} · {meta.academicYear}
              </span>
            </div>
            {showMetaEditor ? (
              <ChevronUp className="w-4 h-4 text-slate-500" />
            ) : (
              <ChevronDown className="w-4 h-4 text-slate-500" />
            )}
          </button>

          {showMetaEditor && (
            <div className="px-5 pb-5 pt-2 border-t border-slate-200 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <label className="block space-y-1 sm:col-span-2 lg:col-span-4">
                <span className="text-xs font-medium text-slate-700">Research Project Title</span>
                <input
                  type="text"
                  value={meta.projectTitle}
                  onChange={(e) => updateMetaField('projectTitle', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Student Full Name</span>
                <input
                  type="text"
                  value={meta.studentName}
                  onChange={(e) => updateMetaField('studentName', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Seat / Roll Number</span>
                <input
                  type="text"
                  value={meta.seatNumber}
                  onChange={(e) => updateMetaField('seatNumber', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Project Guide Name</span>
                <input
                  type="text"
                  value={meta.guideName}
                  onChange={(e) => updateMetaField('guideName', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Head of Department (HOD)</span>
                <input
                  type="text"
                  value={meta.hodName}
                  onChange={(e) => updateMetaField('hodName', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1 sm:col-span-2">
                <span className="text-xs font-medium text-slate-700">College / Department Name</span>
                <input
                  type="text"
                  value={meta.collegeName}
                  onChange={(e) => updateMetaField('collegeName', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Academic Year</span>
                <input
                  type="text"
                  value={meta.academicYear}
                  onChange={(e) => updateMetaField('academicYear', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-slate-700">Submission Month / Date</span>
                <input
                  type="text"
                  value={meta.submissionDate}
                  onChange={(e) => updateMetaField('submissionDate', e.target.value)}
                  className="w-full px-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </label>
            </div>
          )}
        </div>

        {/* Chapter Jump Anchors */}
        <nav className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs font-medium text-slate-600">
          <a href="#doc-cover" className="hover:text-blue-700 hover:underline">Front Matter</a>
          <a href="#doc-ch1" className="hover:text-blue-700 hover:underline">Ch. 1 Intro</a>
          <a href="#doc-ch2" className="hover:text-blue-700 hover:underline">Ch. 2 Literature</a>
          <a href="#doc-ch3" className="hover:text-blue-700 hover:underline">Ch. 3 Methodology</a>
          <a href="#doc-ch4" className="hover:text-blue-700 hover:underline">Ch. 4 Architecture</a>
          <a href="#doc-ch5" className="hover:text-blue-700 hover:underline">Ch. 5 Implementation</a>
          <a href="#doc-ch6" className="hover:text-blue-700 hover:underline">Ch. 6 Results</a>
          <a href="#doc-ch7" className="hover:text-blue-700 hover:underline">Ch. 7 Testing</a>
          <a href="#doc-ch8" className="hover:text-blue-700 hover:underline">Ch. 8 Conclusion</a>
          <a href="#doc-refs" className="hover:text-blue-700 hover:underline">References</a>
          <a href="#doc-appa" className="hover:text-blue-700 hover:underline">Appendices A–C</a>
        </nav>
      </div>

      {/* PRINTABLE ~40-PAGE ACADEMIC DISSERTATION SURFACE */}
      <article
        className={`print-only-document bg-white border border-slate-200 rounded-lg max-w-[900px] mx-auto px-8 sm:px-14 py-12 space-y-12 text-slate-800 leading-relaxed ${
          printPreviewMode ? 'academic-print-preview' : ''
        }`}
      >
        {/* PAGE i: COVER PAGE */}
        <section
          id="doc-cover"
          className="print-cover-page text-center space-y-6 py-8 border-b border-slate-200"
        >
          <div className="space-y-1">
            <p className="text-sm font-bold tracking-wider text-slate-800 uppercase">
              University of Mumbai
            </p>
            <p className="text-sm text-slate-600">
              Faculty of Science and Technology — Master of Science in Information Technology
            </p>
          </div>

          <div className="py-6 space-y-3 max-w-2xl mx-auto">
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">
              A Research Project Dissertation On
            </p>
            <h2 className="text-2xl sm:text-3xl font-bold text-slate-900 leading-snug">
              {meta.projectTitle}
            </h2>
          </div>

          <p className="text-sm text-slate-600 max-w-lg mx-auto">
            Submitted in partial fulfillment of the requirements for the award of the degree of{' '}
            <strong>Master of Science in Information Technology (Semester III — Research Project)</strong>
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 max-w-xl mx-auto pt-6 text-sm border-t border-slate-200">
            <div className="space-y-1">
              <p className="text-xs text-slate-500">Submitted By</p>
              <p className="font-semibold text-slate-900 text-base">{meta.studentName}</p>
              <p className="font-mono text-xs text-slate-600">Seat / Roll No.: {meta.seatNumber}</p>
            </div>
            <div className="space-y-1">
              <p className="text-xs text-slate-500">Under the Supervision and Guidance Of</p>
              <p className="font-semibold text-slate-900 text-base">{meta.guideName}</p>
              <p className="text-xs text-slate-600">Project Guide, Department of IT</p>
            </div>
          </div>

          <div className="pt-6 space-y-1 text-sm">
            <p className="font-semibold text-slate-900">{meta.collegeName}</p>
            <p className="text-xs text-slate-500">
              Academic Year {meta.academicYear} <span aria-hidden="true">·</span> {meta.submissionDate}
            </p>
          </div>
        </section>

        {/* PAGE ii: CERTIFICATE */}
        <section className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 text-center uppercase">Certificate</h2>
          <p className="text-sm text-justify">
            This is to certify that the Research Project Dissertation titled{' '}
            <strong>&ldquo;{meta.projectTitle}&rdquo;</strong> is a bonafide record of original, independent research work carried out by{' '}
            <strong>{meta.studentName}</strong> (Seat / Roll No.:{' '}
            <span className="font-mono">{meta.seatNumber}</span>), a student of{' '}
            <strong>M.Sc. (Information Technology), Semester III</strong>, at{' '}
            <strong>{meta.collegeName}</strong> during the Academic Year{' '}
            <strong>{meta.academicYear}</strong>, in partial fulfillment of the requirements for the Research Project course prescribed by the{' '}
            <strong>University of Mumbai</strong>.
          </p>
          <p className="text-sm text-justify">
            The empirical experiments, supervised machine learning implementations, statistical algorithmic fairness audits, bias mitigation algorithms, and interactive web workbench documented in this dissertation have been verified under academic supervision and have not been previously submitted for the award of any other degree, diploma, or certificate.
          </p>
          <div className="grid grid-cols-2 gap-10 pt-14 text-xs text-slate-700">
            <div className="border-t border-slate-300 pt-2">
              <p className="font-semibold text-slate-900">{meta.guideName}</p>
              <p>Project Guide, Dept. of IT</p>
            </div>
            <div className="border-t border-slate-300 pt-2 text-right">
              <p className="font-semibold text-slate-900">{meta.hodName}</p>
              <p>Head of Department (IT)</p>
            </div>
            <div className="border-t border-slate-300 pt-2 mt-10">
              <p className="font-semibold text-slate-900">External Examiner</p>
              <p>University of Mumbai</p>
            </div>
            <div className="border-t border-slate-300 pt-2 mt-10 text-right">
              <p className="font-semibold text-slate-900">Principal / Institution Seal</p>
              <p>Date: {meta.submissionDate}</p>
            </div>
          </div>
        </section>

        {/* PAGE iii: STUDENT DECLARATION */}
        <section className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Student Declaration &amp; Anti-Plagiarism Undertaking
          </h2>
          <p className="text-sm text-justify">
            I, <strong>{meta.studentName}</strong> (Seat / Roll Number:{' '}
            <span className="font-mono">{meta.seatNumber}</span>), hereby solemnly declare that the Research Project Dissertation titled{' '}
            <strong>&ldquo;{meta.projectTitle}&rdquo;</strong> submitted to the{' '}
            <strong>University of Mumbai</strong> in partial fulfillment of M.Sc. (Information Technology) Semester III is an authentic record of my original research work carried out under the supervision of{' '}
            <strong>{meta.guideName}</strong>.
          </p>
          <p className="text-sm text-justify">
            I further declare that all supervised learning models (L2-Regularized Logistic Regression, CART Decision Tree, Random Forest Ensemble), algorithmic fairness audit routines (Disparate Impact, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, Chi-Square hypothesis testing), bias mitigation interventions (Fairness Through Unawareness, Kamiran–Calders Reweighing, Group Threshold Calibration), and counterfactual simulations reported herein were implemented and empirically verified by me. Every peer-reviewed article, regulatory guideline, and statistical definition consulted during this investigation has been cited in the References chapter.
          </p>
          <div className="grid grid-cols-2 gap-10 pt-14 text-xs text-slate-700">
            <div className="border-t border-slate-300 pt-2">
              <p className="font-semibold text-slate-900">{meta.studentName}</p>
              <p>Signature of Student ({meta.seatNumber})</p>
            </div>
            <div className="border-t border-slate-300 pt-2 text-right">
              <p className="font-semibold text-slate-900">Place: Mumbai</p>
              <p>Date: {meta.submissionDate}</p>
            </div>
          </div>
        </section>

        {/* PAGE iv: ACKNOWLEDGEMENT */}
        <section className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">Acknowledgement</h2>
          <p className="text-sm text-justify">
            The successful completion of this M.Sc. (Information Technology) Semester III Research Project is the result of sustained academic mentorship, methodological feedback, and institutional support.
          </p>
          <p className="text-sm text-justify">
            First and foremost, I express my profound gratitude to my Project Guide,{' '}
            <strong>{meta.guideName}</strong>, whose technical insights on supervised credit scoring, statistical fairness validation, and academic reporting guided every stage of this dissertation—from initial problem formulation through empirical benchmarking.
          </p>
          <p className="text-sm text-justify">
            I extend my sincere appreciation to <strong>{meta.hodName}</strong>, Head of the Department of Information Technology, and the faculty members of{' '}
            <strong>{meta.collegeName}</strong> for fostering an academic environment conducive to applied research in Responsible Artificial Intelligence and Financial Data Science.
          </p>
          <p className="text-sm text-justify">
            Finally, I am deeply thankful to my family, peers, and colleagues for their steady encouragement and constructive discussions throughout the design, validation, and documentation of this research platform.
          </p>
          <div className="pt-8 text-sm">
            <p className="font-semibold text-slate-900">{meta.studentName}</p>
            <p className="text-xs text-slate-600">
              M.Sc. (IT) — Semester III · {meta.submissionDate}
            </p>
          </div>
        </section>

        {/* PAGE v: ABSTRACT */}
        <section id="doc-abstract" className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">Abstract</h2>
          <p className="text-sm text-justify">
            Automated credit underwriting powered by supervised machine learning enables commercial banks, Non-Banking Financial Companies (NBFCs), and FinTech lending platforms to process retail loan applications with high throughput and scoring consistency. Yet predictive classifiers trained on historical loan books frequently inherit, formalize, and scale systemic demographic disparities tied to protected attributes such as Gender, Property Area, Marital Status, and Age Cohort. Standard model selection workflows optimizing solely for aggregate accuracy or ROC-AUC overlook subgroup False Negative Rates, risking both unjust financial exclusion of creditworthy borrowers and non-compliance with regulatory standards including the Equal Employment Opportunity Commission (EEOC) Four-Fifths (80%) Adverse Impact Rule and the Reserve Bank of India (RBI) Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI).
          </p>
          <p className="text-sm text-justify">
            This dissertation designs, implements, and empirically evaluates an integrated, browser-native{' '}
            <strong>Loan Approval Prediction and Algorithmic Bias Analysis</strong> workbench over{' '}
            <span className="font-mono tabular-nums">{summary.totalRecords}</span> retail credit records partitioned via deterministic stratified 80:20 sampling into{' '}
            <span className="font-mono tabular-nums">{summary.trainCount}</span> training and{' '}
            <span className="font-mono tabular-nums">{summary.testCount}</span> held-out test applications. Three supervised classifiers—L2-Regularized Logistic Regression, CART Decision Tree, and a 21-Tree Random Forest Ensemble—are benchmarked across Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, and Binary Cross-Entropy Log-Loss. Concurrently, each model undergoes multi-attribute statistical bias auditing using Disparate Impact (DI), Statistical Parity Difference (SPD), Equal Opportunity Difference (EOD), Average Odds Difference (AOD), Predictive Parity Difference (PPD), and 1-df Pearson Chi-Square significance testing.
          </p>
          <p className="text-sm text-justify">
            On the active baseline classifier (
            <strong>{experiment.activeBaselineEval.modelName}</strong>, Test Accuracy ={' '}
            <strong className="font-mono tabular-nums">{pct(experiment.activeBaselineEval.accuracy)}</strong>, ROC-AUC ={' '}
            <strong className="font-mono tabular-nums">{experiment.activeBaselineEval.rocAuc.toFixed(3)}</strong>), auditing{' '}
            <strong>{activeAttrMeta.label}</strong> exposes a Disparate Impact ratio of{' '}
            <strong className="font-mono tabular-nums">{baseAudit.disparateImpact.toFixed(3)}</strong> (SPD ={' '}
            <span className="font-mono tabular-nums">{signed(baseAudit.statisticalParityDiff)}</span>, EOD ={' '}
            <span className="font-mono tabular-nums">{signed(baseAudit.equalOpportunityDiff)}</span>, p ={' '}
            <span className="font-mono tabular-nums">
              {baseAudit.pValue < 0.001 ? '< 0.001' : baseAudit.pValue.toFixed(3)}
            </span>
            ), classifying the unmitigated pipeline as <strong>{baseAudit.status}</strong>. Empirical comparison of Fairness Through Unawareness, Pre-Processing Kamiran–Calders Reweighing, and Zero-Leakage Post-Processing Group Threshold Optimization demonstrates that naive column deletion leaves residual proxy bias, whereas explicit mitigation raises Disparate Impact to{' '}
            <strong className="font-mono tabular-nums">{mitAudit.disparateImpact.toFixed(3)}</strong> while retaining held-out accuracy at{' '}
            <strong className="font-mono tabular-nums">{pct(experiment.activeMitigatedEval.accuracy)}</strong>.
          </p>
          <p className="text-xs text-slate-600 pt-2">
            <strong>Keywords:</strong> Loan Approval Prediction · Algorithmic Bias Analysis · Fair Machine Learning · Disparate Impact · Equal Opportunity · Kamiran–Calders Reweighing · Group Threshold Optimization · Counterfactual Fairness · Credit Scoring Governance.
          </p>
        </section>

        {/* PAGE vi: TABLE OF CONTENTS */}
        <section className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">Table of Contents</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs border border-slate-300">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                  <th className="p-2 border-r border-slate-200 w-28">Section</th>
                  <th className="p-2 border-r border-slate-200">Chapter / Heading</th>
                  <th className="p-2 text-right w-20">Est. Page</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {TOC_ENTRIES.map((e) => (
                  <tr key={e.title}>
                    <td className="p-2 font-mono font-medium border-r border-slate-200">{e.section}</td>
                    <td className="p-2 border-r border-slate-200">{e.title}</td>
                    <td className="p-2 text-right font-mono tabular-nums">{e.page}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* PAGE vii: LIST OF TABLES */}
        <section className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">List of Tables</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs border border-slate-300">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                  <th className="p-2 border-r border-slate-200 w-24">Table No.</th>
                  <th className="p-2 border-r border-slate-200">Table Title</th>
                  <th className="p-2 w-24">Chapter</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {LIST_OF_TABLES.map((t) => (
                  <tr key={t.no}>
                    <td className="p-2 font-mono font-medium border-r border-slate-200">{t.no}</td>
                    <td className="p-2 border-r border-slate-200">{t.title}</td>
                    <td className="p-2">{t.chapter}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* PAGE viii: LIST OF FIGURES & ABBREVIATIONS */}
        <section className="print-page-break space-y-6 border-b border-slate-200 pb-10">
          <div className="space-y-3">
            <h2 className="text-xl font-bold text-slate-900 uppercase">List of Figures</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-24">Figure No.</th>
                    <th className="p-2 border-r border-slate-200">Figure Caption</th>
                    <th className="p-2 w-24">Chapter</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 1.1</td><td className="p-2 border-r border-slate-200">Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness</td><td className="p-2">Chapter 1</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 3.1</td><td className="p-2 border-r border-slate-200">Five-Stage Loan Approval Prediction, Algorithmic Bias Auditing, and Mitigation Architecture</td><td className="p-2">Chapter 4</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 3.2</td><td className="p-2 border-r border-slate-200">Pre-Processing Reweighing and Post-Processing Threshold Calibration Lifecycle</td><td className="p-2">Chapter 4</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 4.1</td><td className="p-2 border-r border-slate-200">Receiver Operating Characteristic (ROC) Curve Comparison Across Classifiers</td><td className="p-2">Chapter 6</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 4.2</td><td className="p-2 border-r border-slate-200">Normalized Predictive &amp; Protected Feature Importance Profile</td><td className="p-2">Chapter 6</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 4.3</td><td className="p-2 border-r border-slate-200">Subgroup Loan Approval Rates by {activeAttrMeta.label} (Historical vs. Baseline vs. Mitigated)</td><td className="p-2">Chapter 6</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 4.4</td><td className="p-2 border-r border-slate-200">Empirical Accuracy–Fairness Pareto Trade-Off Curve Across Threshold Shifts</td><td className="p-2">Chapter 6</td></tr>
                  <tr><td className="p-2 font-mono border-r border-slate-200">Figure 4.5</td><td className="p-2 border-r border-slate-200">Counterfactual Fairness Invariance Paradigm Across Protected Demographic Flips</td><td className="p-2">Chapter 6</td></tr>
                </tbody>
              </table>
            </div>
          </div>

          <div className="space-y-3 pt-4">
            <h2 className="text-xl font-bold text-slate-900 uppercase">List of Abbreviations &amp; Notation</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-32">Acronym / Symbol</th>
                    <th className="p-2">Technical Definition</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {ABBREVIATIONS.map((a) => (
                    <tr key={a.term}>
                      <td className="p-2 font-mono font-medium border-r border-slate-200">{a.term}</td>
                      <td className="p-2">{a.meaning}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* CHAPTER 1: INTRODUCTION */}
        <section id="doc-ch1" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">Chapter 1: Introduction</h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">1.1 Background and Evolution of Retail Credit Underwriting</h3>
            <p>
              Access to formal credit—spanning housing finance, education loans, personal credit lines, and micro-enterprise capital—acts as a primary driver of economic mobility in India&apos;s expanding digital economy. Historically, retail loan underwriting depended on branch-level manual judgment guided by the traditional &ldquo;Five Cs of Credit&rdquo; (Character, Capacity, Capital, Collateral, and Conditions). While relationship-based underwriting captured local nuance, it suffered from slow processing turnaround, subjective inconsistency across loan officers, and limited scalability as digital application volumes surged.
            </p>
            <p>
              Over the past decade, commercial banks, NBFCs, and FinTech lenders have transitioned toward automated machine learning credit scoring engines. Modern pipelines synthesize credit bureau signals (CIBIL scores and prior repayment histories), household cash-flow indicators (applicant and co-applicant monthly income, Debt-to-Income ratios), collateral geography, and demographic attributes to compute approval probabilities in milliseconds. Although machine learning elevates predictive discrimination and operational efficiency, automated scoring introduces an acute risk: scaling historical bias uniformly across entire borrower populations.
            </p>

            <ReportFigureFrame
              src={REPORT_STATIC_IMAGES.coverFairness.src}
              alt={REPORT_STATIC_IMAGES.coverFairness.alt}
              caption="Figure 1.1: Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness in Retail Lending"
            />

            <h3 className="text-base font-semibold text-slate-900 pt-2">1.2 Motivation and Regulatory Context</h3>
            <p>
              Supervised classifiers are mathematical optimizers rather than neutral arbiters. When trained on legacy lending ledgers shaped by historical financial exclusion, regional credit disparities, or demographic stereotypes, models internalize those patterns as predictive correlations. Global financial regulators have consequently elevated algorithmic fairness to an explicit compliance mandate: the U.S. Equal Credit Opportunity Act (ECOA) and EEOC Four-Fifths (80%) Adverse Impact Rule enforce quantitative Disparate Impact thresholds (DI ≥ 0.80); the European Union AI Act classifies creditworthiness AI as a High-Risk system requiring bias auditing and explainability; and in India, the Reserve Bank of India (RBI) Digital Lending Guidelines (2022) and the RBI Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI, 2025) emphasize fairness, non-discrimination, explainable adverse-action reporting, and periodic bias audits across regulated financial institutions.
            </p>

            <h3 className="text-base font-semibold text-slate-900 pt-2">1.3 Problem Statement and Research Questions</h3>
            <p>
              Conventional retail loan classifiers minimize aggregate classification error while remaining statistically blind to subgroup error distributions. Consequently, qualified borrowers from unprivileged cohorts—including female applicants, rural property owners, single earners, and young (18–29) or senior (60+) applicants—suffer disproportionately elevated False Negative Rates (unjustified rejections). Moreover, naive removal of protected columns (&ldquo;Fairness Through Unawareness&rdquo;) fails to neutralize bias when correlated financial variables act as indirect demographic proxies. This study systematically investigates four Research Questions:
            </p>
            <ul className="list-disc pl-5 space-y-1.5">
              <li><strong>RQ1 (Predictive Benchmarking):</strong> How do L2-Regularized Logistic Regression, CART Decision Tree, and Random Forest Ensemble compare on retail loan approval prediction across Accuracy, F1-Score, ROC-AUC, and Log-Loss?</li>
              <li><strong>RQ2 (Multi-Attribute Bias Quantification):</strong> To what extent do unmitigated credit classifiers exhibit statistically significant group disparities across Gender, Property Area, Marital Status, and Age Group under EEOC Disparate Impact and Chi-Square independence tests?</li>
              <li><strong>RQ3 (Proxy Bias Verification):</strong> Does deleting protected attributes (&ldquo;Fairness Through Unawareness&rdquo;) eliminate Disparate Impact, or do correlated income and credit indicators preserve indirect discrimination?</li>
              <li><strong>RQ4 (Mitigation &amp; Trade-Off Analysis):</strong> How effectively do Kamiran–Calders Reweighing and Post-Processing Group Threshold Optimization restore fairness compliance, and what is the empirical accuracy cost along the Pareto frontier?</li>
            </ul>

            <h3 className="text-base font-semibold text-slate-900 pt-2">1.4 Research Objectives and Scope</h3>
            <ol className="list-decimal pl-5 space-y-1.5">
              <li>Build a deterministic, browser-native ML research workbench supporting realistic Indian retail banking benchmarks and custom external CSV upload.</li>
              <li>Implement L2 Logistic Regression, Weighted CART Decision Tree, and Bagged Random Forest Ensemble from first principles with exact sample-weight support.</li>
              <li>Audit demographic fairness across four protected attributes using DI, SPD, EOD, AOD, Predictive Parity, and 1-df Pearson Chi-Square significance testing.</li>
              <li>Compare Fairness Through Unawareness, Pre-Processing Reweighing, and Zero-Leakage Post-Processing Threshold Optimization across the Accuracy–Fairness Pareto frontier.</li>
              <li>Deliver individual local feature attributions, live counterfactual attribute-flip testing, Google Drive cloud sync, and live-synced academic dissertation export.</li>
            </ol>

            <h3 className="text-base font-semibold text-slate-900 pt-2">1.5 Organization of the Dissertation</h3>
            <p>
              Chapter 2 reviews peer-reviewed fairness literature and bias taxonomies; Chapter 3 formulates the dataset engineering and mathematical foundations; Chapter 4 details system requirements, architecture, and cloud security governance; Chapter 5 presents implementation details and core pseudocode; Chapter 6 reports empirical results, multi-attribute bias audits, and live counterfactual case studies; Chapter 7 documents verification testing, validity threats, and RBI governance alignment; and Chapter 8 concludes with limitations and future research directions.
            </p>
          </div>
        </section>

        {/* CHAPTER 2: LITERATURE REVIEW */}
        <section id="doc-ch2" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 2: Literature Review &amp; Theoretical Foundations
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">2.1 Evolution of Quantitative Credit Scoring</h3>
            <p>
              Statistical credit scoring evolved from Durand&apos;s (1941) discriminant analysis to empirical bureau scorecards (FICO and India&apos;s CIBIL score) and modern machine learning ensembles. Logistic Regression remains widely valued in regulated banking due to calibrated probabilities and linear feature interpretability, whereas CART Decision Trees and Breiman&apos;s (2001) Random Forests capture nonlinear interactions among credit score brackets, Debt-to-Income ratios, and collateral characteristics—while simultaneously heightening susceptibility to indirect demographic proxy correlations.
            </p>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              2.2 Taxonomy of Algorithmic Bias in Credit Scoring (Table 2.1)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Bias Type</th>
                    <th className="p-2 border-r border-slate-200">Lifecycle Stage</th>
                    <th className="p-2 border-r border-slate-200">Statistical Mechanism</th>
                    <th className="p-2">Retail Credit Manifestation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {BIAS_TAXONOMY_ROWS.map((r) => (
                    <tr key={r.type}>
                      <td className="p-2 font-medium border-r border-slate-200">{r.type}</td>
                      <td className="p-2 border-r border-slate-200">{r.stage}</td>
                      <td className="p-2 border-r border-slate-200">{r.mechanism}</td>
                      <td className="p-2">{r.creditExample}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              2.3 Comparative Synthesis of Peer-Reviewed Research (Table 2.2)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-44">Author(s) &amp; Year</th>
                    <th className="p-2 border-r border-slate-200 w-40">Domain / Technique</th>
                    <th className="p-2">Core Contribution &amp; Research Relevance</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {LITERATURE_PAPERS.map((p) => (
                    <tr key={`${p.authors}-${p.year}`}>
                      <td className="p-2 font-medium border-r border-slate-200">
                        {p.authors} ({p.year})
                      </td>
                      <td className="p-2 border-r border-slate-200">{p.focus}</td>
                      <td className="p-2">{p.findings}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              2.4 Group Fairness, Counterfactual Fairness &amp; The Impossibility Theorem
            </h3>
            <p>
              Algorithmic fairness literature distinguishes three complementary criteria: <strong>Group Statistical Parity</strong> (Disparate Impact &amp; SPD, aligned with EEOC 4/5ths legal screening), <strong>Error-Rate Parity</strong> (Equal Opportunity &amp; Equalized Odds proposed by Hardt et al., 2016, protecting qualified unprivileged applicants from elevated rejection rates), and <strong>Individual / Counterfactual Fairness</strong> (Dwork et al., 2012; Kusner et al., 2017, demanding decision invariance when a protected trait is flipped while holding financial merit constant). Crucially, the Impossibility Theorem proven independently by Kleinberg et al. (2017) and Chouldechova (2017) establishes that whenever group base rates differ, no imperfect classifier can satisfy calibration, positive-class balance, and negative-class balance simultaneously—necessitating transparent metric prioritization and explicit Pareto trade-off evaluation.
            </p>
            <h3 className="text-base font-semibold text-slate-900 pt-2">2.5 Research Gap Addressed</h3>
            <p>
              Existing academic fairness prototypes typically operate as static Python notebooks disconnected from operational credit inspection and compliance reporting. This project unifies multi-model classification, multi-attribute statistical hypothesis testing, pre- and post-processing mitigation, live individual counterfactual flip auditing, and automated academic reporting within one auditable web workbench.
            </p>
          </div>
        </section>

        {/* CHAPTER 3: RESEARCH METHODOLOGY & MATHEMATICAL FORMULATIONS */}
        <section id="doc-ch3" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 3: Research Methodology &amp; Mathematical Formulations
          </h2>

          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">
              3.1 Fairness-Aware CRISP-DM Lifecycle &amp; Feature Schema (Table 3.1)
            </h3>
            <p>
              The study adopts a six-stage Fairness-Aware CRISP-DM methodology over{' '}
              <strong>{summary.sourceLabel}</strong> ({summary.totalRecords} total records;{' '}
              {summary.trainCount} training / {summary.testCount} stratified test). Table 3.1 details the complete 16-attribute schema, preprocessing pipelines, and sensitivity classification.
            </p>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Column</th>
                    <th className="p-2 border-r border-slate-200">Type</th>
                    <th className="p-2 border-r border-slate-200">Domain</th>
                    <th className="p-2 border-r border-slate-200">Transformation</th>
                    <th className="p-2">Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {FEATURE_SCHEMA_ROWS.map((f) => (
                    <tr key={f.col}>
                      <td className="p-2 font-mono border-r border-slate-200">{f.col}</td>
                      <td className="p-2 border-r border-slate-200">{f.type}</td>
                      <td className="p-2 border-r border-slate-200">{f.domain}</td>
                      <td className="p-2 border-r border-slate-200">{f.transform}</td>
                      <td className="p-2 font-medium">{f.role}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              3.2 Exploratory Base-Rate Disparity Profile (Table 3.2)
            </h3>
            <p>
              Mean monthly applicant income is{' '}
              <span className="font-mono tabular-nums">
                ₹{Math.round(summary.avgApplicantIncome).toLocaleString('en-IN')}
              </span>
              , mean requested loan amount is{' '}
              <span className="font-mono tabular-nums">₹{summary.avgLoanAmount.toFixed(1)} Lakhs</span>, mean CIBIL score is{' '}
              <span className="font-mono tabular-nums">{Math.round(summary.avgCibilScore)}</span>, clean credit history accounts for{' '}
              <span className="font-mono tabular-nums">{pct(summary.cleanCreditShare)}</span>, and overall historical approval rate is{' '}
              <span className="font-mono tabular-nums">{pct(summary.overallApprovalRate)}</span>. Table 3.2 quantifies subgroup base rates prior to model fitting.
            </p>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Protected Attribute</th>
                    <th className="p-2 border-r border-slate-200">Subgroup</th>
                    <th className="p-2 text-right border-r border-slate-200">Count (n)</th>
                    <th className="p-2 text-right border-r border-slate-200">Portfolio Share</th>
                    <th className="p-2 text-right">Historical Approval Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {ATTRS.flatMap((attr) =>
                    summary.byAttribute[attr].map((g) => (
                      <tr key={`${attr}-${g.group}`}>
                        <td className="p-2 border-r border-slate-200">{ATTRIBUTE_META[attr].label}</td>
                        <td className="p-2 font-medium border-r border-slate-200">{g.group}</td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">{g.count}</td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">{pct(g.share)}</td>
                        <td className="p-2 text-right font-mono tabular-nums">{pct(g.approvalRate)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              3.3 Mathematical Formulations — Classifiers, Fairness &amp; Mitigation
            </h3>
            <div className="space-y-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded-md p-4 leading-relaxed print-avoid-break">
              <p><strong>L2 Logistic Regression:</strong> P(Y=1|z) = σ(wᵀz + b);  L(w,b) = -(1/Σωᵢ) Σ ωᵢ[yᵢ log pᵢ + (1-yᵢ)log(1-pᵢ)] + (λ/2)||w||₂²</p>
              <p><strong>Weighted CART Gini Impurity:</strong> G(S) = 1 − p_S² − (1 − p_S)²,  ΔG = W_S·G(S) − [W_L·G(S_L) + W_R·G(S_R)]</p>
              <p><strong>Random Forest Ensemble:</strong> P_RF(Y=1|x) = (1/21) Σ_{'{b=1..21}'} P_b(Y=1|x), m_try = ⌈√d⌉ + 1</p>
              <p><strong>Disparate Impact (DI):</strong> DI = P(Ŷ = 1 | A = unpriv) / P(Ŷ = 1 | A = priv)  [EEOC Fair if DI ≥ 0.80]</p>
              <p><strong>Statistical Parity Diff (SPD):</strong> SPD = P(Ŷ = 1 | A = unpriv) − P(Ŷ = 1 | A = priv)  [Ideal = 0.00]</p>
              <p><strong>Equal Opportunity Diff (EOD):</strong> EOD = TPR_unpriv − TPR_priv;  <strong>AOD:</strong> 0.5·[(FPR_u−FPR_p)+(TPR_u−TPR_p)]</p>
              <p><strong>Pearson Chi-Square (1 df):</strong> χ² = N(ad − bc)² / [(a+b)(c+d)(a+c)(b+d)],  p = erfc(√(χ²/2))</p>
              <p><strong>Kamiran–Calders Reweighing:</strong> W(A=a, Y=y) = [P(A=a) · P(Y=y)] / P(A=a ∧ Y=y)</p>
            </div>
          </div>
        </section>

        {/* CHAPTER 4: SYSTEM ANALYSIS, DESIGN & ARCHITECTURE */}
        <section id="doc-ch4" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 4: System Analysis, Design &amp; Architecture
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">
              4.1 Software Requirements Specification (Table 4.1)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-16">ID</th>
                    <th className="p-2 border-r border-slate-200 w-24">Category</th>
                    <th className="p-2 border-r border-slate-200">Requirement Specification</th>
                    <th className="p-2 w-48">Verification</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {SRS_ROWS.map((r) => (
                    <tr key={r.id}>
                      <td className="p-2 font-mono font-semibold border-r border-slate-200">{r.id}</td>
                      <td className="p-2 border-r border-slate-200">{r.category}</td>
                      <td className="p-2 border-r border-slate-200">{r.requirement}</td>
                      <td className="p-2">{r.verification}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              4.2 End-to-End System Architecture &amp; Calibration Lifecycle
            </h3>
            <p>
              FairLend Research Studio executes all numerical model fitting, statistical auditing, counterfactual flips, and canvas chart synthesis deterministically in the browser, while integrating Firebase Google OAuth 2.0 and Google Drive API v3 for cloud report archival and dataset import. Figures 3.1 and 3.2 illustrate the five-stage architecture and bias calibration lifecycle.
            </p>

            {/* Figure 3.1: Inline SVG System Architecture Diagram */}
            <figure className="print-avoid-break border border-slate-200 rounded-md p-5 bg-slate-50/40">
              <svg
                viewBox="0 0 760 155"
                className="w-full h-auto"
                role="img"
                aria-label="Five-stage Fair Loan Prediction System Architecture Diagram"
              >
                <defs>
                  <marker
                    id="arch-arrow"
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
                  </marker>
                </defs>
                {[
                  { x: 12, title: '1. Data Ingestion', sub1: '614 Loan Records', sub2: 'or Custom / Drive CSV' },
                  { x: 162, title: '2. Preprocessing', sub1: 'Z-Score & Log10', sub2: '80:20 Stratified Split' },
                  { x: 312, title: '3. Model Training', sub1: 'LogReg / CART / RF', sub2: 'Sample Reweighing' },
                  { x: 462, title: '4. Fairness Audit', sub1: 'DI, SPD, EOD, AOD', sub2: 'Threshold Calibration' },
                  { x: 612, title: '5. Explain & Report', sub1: 'Counterfactual Flips', sub2: '40-Page Thesis & Drive' },
                ].map((box, idx) => (
                  <g key={box.title}>
                    <rect
                      x={box.x}
                      y={24}
                      width={132}
                      height={94}
                      rx={6}
                      fill="#ffffff"
                      stroke={idx === 3 ? '#1d4ed8' : '#cbd5e1'}
                      strokeWidth={idx === 3 ? 1.8 : 1.2}
                    />
                    <text x={box.x + 66} y={52} textAnchor="middle" fontSize="11" fontWeight="700" fill="#0f172a">
                      {box.title}
                    </text>
                    <text x={box.x + 66} y={76} textAnchor="middle" fontSize="10" fill="#475569">
                      {box.sub1}
                    </text>
                    <text x={box.x + 66} y={94} textAnchor="middle" fontSize="10" fill="#64748b">
                      {box.sub2}
                    </text>
                    {idx < 4 && (
                      <line
                        x1={box.x + 132}
                        y1={71}
                        x2={box.x + 159}
                        y2={71}
                        stroke="#475569"
                        strokeWidth="1.4"
                        markerEnd="url(#arch-arrow)"
                      />
                    )}
                  </g>
                ))}
                <text x="380" y="142" textAnchor="middle" fontSize="10.5" fill="#475569">
                  Figure 3.1: Five-Stage Loan Approval Prediction, Algorithmic Bias Auditing, and Mitigation Architecture
                </text>
              </svg>
            </figure>

            <ReportFigureFrame
              src={REPORT_STATIC_IMAGES.biasPipeline.src}
              alt={REPORT_STATIC_IMAGES.biasPipeline.alt}
              caption="Figure 3.2: Pre-Processing Reweighing and Post-Processing Threshold Calibration Lifecycle"
            />

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              4.3 Modular Software Component Matrix (Table 4.2)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-48">Module Path</th>
                    <th className="p-2 border-r border-slate-200">Architectural Responsibility</th>
                    <th className="p-2 w-48">Key Exports</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {ARCHITECTURE_MODULES.map((m) => (
                    <tr key={m.module}>
                      <td className="p-2 font-mono border-r border-slate-200">{m.module}</td>
                      <td className="p-2 border-r border-slate-200">{m.responsibility}</td>
                      <td className="p-2 font-mono text-[11px]">{m.keyExports}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              4.4 Security, Privacy &amp; Responsible Cloud Governance
            </h3>
            <p>
              Three safeguards govern user data integrity: (1) <strong>In-Memory OAuth Token Isolation</strong>—Google Drive bearer tokens reside strictly in volatile memory and clear immediately upon sign-out or HTTP 401 expiry; (2) <strong>Mandatory Confirmation Modals</strong>—every mutating or destructive Drive API request (Google Doc save, Word/CSV upload, rename, or permanent deletion) blocks until the user explicitly confirms; and (3) <strong>Local-First Dataset Processing</strong>—uploaded loan CSV files are evaluated entirely in browser memory with zero third-party server transmission.
            </p>
          </div>
        </section>

        {/* CHAPTER 5: IMPLEMENTATION & EXPERIMENTAL SETUP */}
        <section id="doc-ch5" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 5: Implementation &amp; Experimental Setup
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">
              5.1 Technology Stack &amp; Hyperparameters (Tables 5.1 &amp; 5.2)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-44">Layer</th>
                    <th className="p-2 border-r border-slate-200 w-52">Selected Technology</th>
                    <th className="p-2">Engineering Rationale</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {TECH_STACK_ROWS.map((t) => (
                    <tr key={t.layer}>
                      <td className="p-2 font-medium border-r border-slate-200">{t.layer}</td>
                      <td className="p-2 border-r border-slate-200">{t.technology}</td>
                      <td className="p-2">{t.versionRole}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="overflow-x-auto print-avoid-break pt-2">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-36">Component</th>
                    <th className="p-2 border-r border-slate-200 w-40">Hyperparameter</th>
                    <th className="p-2 border-r border-slate-200 w-44">Configured Value</th>
                    <th className="p-2">Justification</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {HYPERPARAM_ROWS.map((h) => (
                    <tr key={`${h.model}-${h.parameter}`}>
                      <td className="p-2 font-medium border-r border-slate-200">{h.model}</td>
                      <td className="p-2 border-r border-slate-200">{h.parameter}</td>
                      <td className="p-2 font-mono border-r border-slate-200">{h.value}</td>
                      <td className="p-2">{h.justification}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              5.2 Core Algorithmic Pseudocode Listings
            </h3>
            <div className="space-y-3 print-avoid-break">
              <p className="text-xs font-semibold text-slate-700">
                Listing 5.1: Sample-Weighted L2-Regularized Logistic Regression
              </p>
              <pre className="text-[11px] font-mono bg-slate-50 border border-slate-200 rounded-md p-3.5 overflow-x-auto leading-relaxed">
{`Algorithm 1: WeightedLogisticRegression(TrainRecords, SampleWeights w, lr=0.35, lambda=0.018, epochs=260)
  1. Extract raw feature matrix X_raw (omit protected columns if Unawareness=true)
  2. Fit Z-score scaler (mu_j, sigma_j) strictly on X_raw; transform X <- (X_raw - mu) / sigma
  3. Initialize weights theta <- 0^d, bias b <- 0, totalWeight W <- sum(w_i)
  4. For epoch = 1 to epochs:
       grad_theta <- 0^d; grad_b <- 0
       For each sample i = 1 to n:
         p_i <- sigmoid(b + theta^T * x_i);  err_i <- (p_i - y_i) * w_i
         grad_b += err_i;  grad_theta += err_i * x_i
       b <- b - lr * (grad_b / W);  theta <- theta - lr * (grad_theta / W + lambda * theta)
  5. Return predictor P(Y=1|x) = sigmoid(b + theta^T * z) and local explainer c_j(x) = theta_j * z_j`}
              </pre>
            </div>

            <div className="space-y-3 print-avoid-break">
              <p className="text-xs font-semibold text-slate-700">
                Listing 5.2: Kamiran–Calders Pre-Processing Reweighing &amp; Zero-Leakage Threshold Optimization
              </p>
              <pre className="text-[11px] font-mono bg-slate-50 border border-slate-200 rounded-md p-3.5 overflow-x-auto leading-relaxed">
{`Algorithm 2: KamiranCaldersReweighing(TrainRecords, SensitiveAttribute A)
  1. Count cells N_pp(priv,Y=1), N_pn(priv,Y=0), N_up(unpriv,Y=1), N_un(unpriv,Y=0)
  2. Compute exact weights: w(a,y) = (Count(A=a) * Count(Y=y)) / (N * Count(A=a, Y=y))
  3. Retrain classifier passing per-sample weight vector w[i]

Algorithm 3: OptimizeFairThresholds(BaseModel, TrainRecords, SensitiveAttribute A)
  1. Precompute probabilities p_i <- BaseModel.predictProba(r_i) strictly on TrainRecords
  2. Grid search tau_priv in [0.42..0.68] and tau_unpriv in [0.24..0.54] (step 0.02):
       J(tau_p, tau_u) = Accuracy - 0.55*|1 - min(DI, 1/DI)| - 0.35*|EOD| + 0.14*I(0.88 <= DI <= 1.08)
  3. Apply optimal (tau_priv*, tau_unpriv*) unchanged onto held-out TestRecords`}
              </pre>
            </div>
          </div>
        </section>

        {/* CHAPTER 6: EMPIRICAL RESULTS, BIAS AUDIT & COMPARATIVE ANALYSIS */}
        <section id="doc-ch6" className="print-page-break space-y-6 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 6: Empirical Results, Bias Audit &amp; Comparative Analysis
          </h2>

          {/* Table 6.1 & 6.2 */}
          <div className="space-y-3 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.1 Baseline Supervised Classifier Benchmark (Tables 6.1 &amp; 6.2, Test n = {summary.testCount})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Classifier Model</th>
                    <th className="p-2 text-right border-r border-slate-200">Accuracy</th>
                    <th className="p-2 text-right border-r border-slate-200">Precision</th>
                    <th className="p-2 text-right border-r border-slate-200">Recall</th>
                    <th className="p-2 text-right border-r border-slate-200">F1-Score</th>
                    <th className="p-2 text-right border-r border-slate-200">Specificity</th>
                    <th className="p-2 text-right border-r border-slate-200">ROC-AUC</th>
                    <th className="p-2 text-right">Log-Loss</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                  {MODEL_IDS.map((id) => {
                    const m = experiment.modelEvaluations[id];
                    return (
                      <tr key={id}>
                        <td className="p-2 font-sans font-medium text-slate-900 border-r border-slate-200">
                          {m.modelName}
                        </td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(m.accuracy)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(m.precision)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(m.recall)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(m.f1Score)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(m.specificity)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{m.rocAuc.toFixed(3)}</td>
                        <td className="p-2 text-right">{m.logLoss.toFixed(3)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <table className="w-full text-left border-collapse text-xs border border-slate-300">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                  <th className="p-2 border-r border-slate-200">
                    Table 6.2 — Confusion Matrix ({experiment.activeBaselineEval.modelName})
                  </th>
                  <th className="p-2 text-right border-r border-slate-200">Predicted: Approved (1)</th>
                  <th className="p-2 text-right">Predicted: Rejected (0)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                <tr>
                  <td className="p-2 font-sans font-medium border-r border-slate-200">Actual: Approved (1)</td>
                  <td className="p-2 text-right border-r border-slate-200">TP = {cm.tp}</td>
                  <td className="p-2 text-right">FN = {cm.fn}</td>
                </tr>
                <tr>
                  <td className="p-2 font-sans font-medium border-r border-slate-200">Actual: Rejected (0)</td>
                  <td className="p-2 text-right border-r border-slate-200">FP = {cm.fp}</td>
                  <td className="p-2 text-right">TN = {cm.tn}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <ReportFigureFrame
            src={liveChartImages.roc}
            alt="ROC Curve Comparison for Logistic Regression, Random Forest, and Decision Tree"
            caption="Figure 4.1: Receiver Operating Characteristic (ROC) Curve Comparison Across Supervised Classifiers"
          />

          {/* Table 6.3 & Figure 4.2 */}
          <div className="space-y-2 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.2 Feature Importance &amp; Protected Signal Leakage (Table 6.3)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 text-center border-r border-slate-200 w-14">Rank</th>
                    <th className="p-2 border-r border-slate-200">Feature Name</th>
                    <th className="p-2 border-r border-slate-200">Feature Category</th>
                    <th className="p-2 text-right">Normalized Weight</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {experiment.activeBaselineEval.featureImportances.slice(0, 10).map((f, i) => (
                    <tr key={f.featureKey}>
                      <td className="p-2 text-center font-mono border-r border-slate-200">{i + 1}</td>
                      <td className="p-2 font-medium border-r border-slate-200">{f.label}</td>
                      <td className="p-2 border-r border-slate-200">
                        {f.isProtected ? 'Protected / Sensitive' : 'Financial / Credit'}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums">{pct(f.importance)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <ReportFigureFrame
            src={liveChartImages.importance}
            alt="Normalized Feature Importance Chart comparing financial signals and protected attributes"
            caption={`Figure 4.2: Normalized Feature Importance Profile (${experiment.activeBaselineEval.modelName}) Highlighting Protected Demographic Signals`}
          />

          {/* Table 6.4 */}
          <div className="space-y-2 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.3 Multi-Attribute Baseline Algorithmic Bias Audit (Table 6.4)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Attribute</th>
                    <th className="p-2 border-r border-slate-200">Privileged Rate</th>
                    <th className="p-2 border-r border-slate-200">Unprivileged Rate</th>
                    <th className="p-2 text-right border-r border-slate-200">DI Ratio</th>
                    <th className="p-2 text-right border-r border-slate-200">SPD</th>
                    <th className="p-2 text-right border-r border-slate-200">EOD</th>
                    <th className="p-2 text-right border-r border-slate-200">AOD</th>
                    <th className="p-2 text-right border-r border-slate-200">p-value</th>
                    <th className="p-2 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {ATTRS.map((attr) => {
                    const a = experiment.auditsByAttributeBaseline[attr];
                    return (
                      <tr key={attr}>
                        <td className="p-2 font-medium text-slate-900 border-r border-slate-200">
                          {a.attributeLabel}
                        </td>
                        <td className="p-2 border-r border-slate-200">
                          {a.privilegedLabel} (<span className="font-mono">{pct(a.privilegedRate)}</span>)
                        </td>
                        <td className="p-2 border-r border-slate-200">
                          {a.unprivilegedLabel} (<span className="font-mono">{pct(a.unprivilegedRate)}</span>)
                        </td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                          {a.disparateImpact.toFixed(3)}
                        </td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                          {signed(a.statisticalParityDiff)}
                        </td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                          {signed(a.equalOpportunityDiff)}
                        </td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                          {signed(a.averageOddsDiff)}
                        </td>
                        <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                          {a.pValue < 0.001 ? '< 0.001' : a.pValue.toFixed(3)}
                        </td>
                        <td className="p-2 text-right font-semibold">{a.status}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Table 6.5 & Figure 4.3 */}
          <div className="space-y-2 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.4 Subgroup-Level Error &amp; Approval Breakdown — {activeAttrMeta.label} (Table 6.5)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Subgroup</th>
                    <th className="p-2 text-right border-r border-slate-200">Test n</th>
                    <th className="p-2 text-right border-r border-slate-200">Actual</th>
                    <th className="p-2 text-right border-r border-slate-200">Baseline</th>
                    <th className="p-2 text-right border-r border-slate-200">Mitigated</th>
                    <th className="p-2 text-right border-r border-slate-200">TPR</th>
                    <th className="p-2 text-right border-r border-slate-200">FPR</th>
                    <th className="p-2 text-right">Accuracy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                  {baseAudit.subgroups.map((sg, idx) => {
                    const mitSg = mitAudit.subgroups[idx];
                    return (
                      <tr key={sg.groupValue}>
                        <td className="p-2 font-sans font-medium border-r border-slate-200">
                          {sg.groupValue} ({sg.isPrivileged ? 'Priv' : 'Unpriv'})
                        </td>
                        <td className="p-2 text-right border-r border-slate-200">{sg.count}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(sg.actualApprovalRate)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(sg.predictedApprovalRate)}</td>
                        <td className="p-2 text-right border-r border-slate-200">
                          {pct(mitSg?.predictedApprovalRate ?? sg.predictedApprovalRate)}
                        </td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(sg.tpr)}</td>
                        <td className="p-2 text-right border-r border-slate-200">{pct(sg.fpr)}</td>
                        <td className="p-2 text-right">{pct(sg.accuracy)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <ReportFigureFrame
            src={liveChartImages.disparity}
            alt={`Subgroup loan approval rates across ${activeAttrMeta.label} before and after bias mitigation`}
            caption={`Figure 4.3: Subgroup Loan Approval Rates by ${activeAttrMeta.label} — Historical Truth vs. Baseline vs. Mitigated Model`}
          />

          {/* Table 6.6: Mitigation Benchmark */}
          <div className="space-y-2 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.5 Pre- vs. Post-Processing Mitigation Benchmark (Table 6.6)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Mitigation Strategy</th>
                    <th className="p-2 border-r border-slate-200">Stage</th>
                    <th className="p-2 text-right border-r border-slate-200">Accuracy</th>
                    <th className="p-2 text-right border-r border-slate-200">F1-Score</th>
                    <th className="p-2 text-right border-r border-slate-200">ROC-AUC</th>
                    <th className="p-2 text-right border-r border-slate-200">DI Ratio</th>
                    <th className="p-2 text-right border-r border-slate-200">SPD</th>
                    <th className="p-2 text-right border-r border-slate-200">EOD</th>
                    <th className="p-2 text-right">Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {experiment.mitigationRows.map((row) => (
                    <tr key={row.strategy}>
                      <td className="p-2 font-medium text-slate-900 border-r border-slate-200">
                        {row.strategyLabel}
                      </td>
                      <td className="p-2 border-r border-slate-200">{row.stage}</td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {pct(row.accuracy)}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {pct(row.f1Score)}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {row.rocAuc.toFixed(3)}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {row.disparateImpact.toFixed(3)}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {signed(row.statisticalParityDiff)}
                      </td>
                      <td className="p-2 text-right font-mono tabular-nums border-r border-slate-200">
                        {signed(row.equalOpportunityDiff)}
                      </td>
                      <td className="p-2 text-right font-semibold">{row.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Table 6.7 & Figure 4.4: Trade-Off */}
          <div className="space-y-2 print-avoid-break">
            <h3 className="text-base font-semibold text-slate-900">
              6.6 Empirical Accuracy–Fairness Pareto Trade-Off Schedule (Table 6.7)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Calibration Shift (Δ)</th>
                    <th className="p-2 text-right border-r border-slate-200">Test Accuracy</th>
                    <th className="p-2 text-right border-r border-slate-200">F1-Score</th>
                    <th className="p-2 text-right border-r border-slate-200">Disparate Impact</th>
                    <th className="p-2 text-right border-r border-slate-200">SPD</th>
                    <th className="p-2 text-right">EOD</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                  {experiment.tradeoffCurve.map((pt) => (
                    <tr key={pt.label}>
                      <td className="p-2 font-sans border-r border-slate-200">{pt.label}</td>
                      <td className="p-2 text-right border-r border-slate-200">{pt.accuracy.toFixed(1)}%</td>
                      <td className="p-2 text-right border-r border-slate-200">{pt.f1Score.toFixed(1)}%</td>
                      <td className="p-2 text-right border-r border-slate-200">{pt.disparateImpact.toFixed(3)}</td>
                      <td className="p-2 text-right border-r border-slate-200">{signed(pt.statisticalParityDiff)}</td>
                      <td className="p-2 text-right">{signed(pt.equalOpportunityDiff)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <ReportFigureFrame
            src={liveChartImages.tradeoff}
            alt="Accuracy versus Disparate Impact Pareto Trade-Off Curve"
            caption={`Figure 4.4: Empirical Accuracy–Fairness Trade-Off Curve Across Threshold Calibration Shifts (${activeAttrMeta.label})`}
          />

          {/* 6.7 Counterfactual Case Studies */}
          <div className="space-y-3">
            <h3 className="text-base font-semibold text-slate-900">
              6.7 Individual Counterfactual Fairness Case Studies (Table 6.8)
            </h3>
            <p className="text-sm text-justify">
              Complementing group parity metrics, individual counterfactual testing freezes all financial credentials (income, loan principal, tenure, CIBIL score, credit history) and flips one protected trait at a time. Table 6.8 reports live model outputs across three representative retail borrower profiles.
            </p>
            <ReportFigureFrame
              src={REPORT_STATIC_IMAGES.counterfactualPrism.src}
              alt={REPORT_STATIC_IMAGES.counterfactualPrism.alt}
              caption="Figure 4.5: Counterfactual Fairness Invariance Paradigm — Auditing Identical Financial Profiles Across Protected Attribute Flips"
            />
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200">Case Profile</th>
                    <th className="p-2 border-r border-slate-200">Financial &amp; Demographic Inputs</th>
                    <th className="p-2 text-center border-r border-slate-200">Baseline</th>
                    <th className="p-2 text-center border-r border-slate-200">Mitigated</th>
                    <th className="p-2">Baseline Counterfactual Flips</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {caseStudies.map((c) => (
                    <tr key={c.caseId}>
                      <td className="p-2 border-r border-slate-200 font-medium">
                        <span className="font-mono">{c.caseId}</span> · {c.profileLabel}
                      </td>
                      <td className="p-2 border-r border-slate-200">
                        <div>{c.financialSummary}</div>
                        <div className="text-slate-500 mt-0.5">{c.protectedProfile}</div>
                      </td>
                      <td className="p-2 text-center font-mono border-r border-slate-200">
                        <strong>{c.baselineDecision}</strong>
                        <div className="text-[11px] text-slate-500">{c.baselineProb}</div>
                      </td>
                      <td className="p-2 text-center font-mono border-r border-slate-200">
                        <strong>{c.mitigatedDecision}</strong>
                        <div className="text-[11px] text-slate-500">{c.mitigatedProb}</div>
                      </td>
                      <td className="p-2">{c.flippedAttributes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* CHAPTER 7: TESTING, VALIDATION & GOVERNANCE */}
        <section id="doc-ch7" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 7: System Testing, Validity Threats &amp; Ethical Governance
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">
              7.1 Verification &amp; Validation Test Suite (Table 7.1)
            </h3>
            <div className="overflow-x-auto print-avoid-break">
              <table className="w-full text-left border-collapse text-xs border border-slate-300">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                    <th className="p-2 border-r border-slate-200 w-14">ID</th>
                    <th className="p-2 border-r border-slate-200">Test Case</th>
                    <th className="p-2 border-r border-slate-200">Condition</th>
                    <th className="p-2 border-r border-slate-200">Expected Outcome</th>
                    <th className="p-2 text-right w-16">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {TEST_SUITE_ROWS.map((t) => (
                    <tr key={t.id}>
                      <td className="p-2 font-mono font-medium border-r border-slate-200">{t.id}</td>
                      <td className="p-2 font-medium border-r border-slate-200">{t.testCase}</td>
                      <td className="p-2 border-r border-slate-200">{t.inputCondition}</td>
                      <td className="p-2 border-r border-slate-200">{t.expectedOutcome}</td>
                      <td className="p-2 text-right font-semibold text-emerald-700">{t.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3 className="text-base font-semibold text-slate-900 pt-2">
              7.2 Threats to Validity &amp; RBI Responsible Lending Governance
            </h3>
            <p>
              Internal validity is preserved via deterministic Mulberry32 PRNG seeds and strict train-only Z-score scaling and threshold calibration. External validity is enhanced by supporting custom local and Google Drive CSV uploads so institutions can test proprietary portfolios directly. Aligned with RBI Digital Lending Guidelines and FREE-AI principles, operational deployment should pair DI ≥ 0.80 pre-deployment gates with human review of borderline scores (±5% around cutoff), plain-language adverse-action reason codes, and quarterly production fairness drift audits.
            </p>
          </div>
        </section>

        {/* CHAPTER 8: CONCLUSION, LIMITATIONS & FUTURE SCOPE */}
        <section id="doc-ch8" className="print-page-break space-y-5 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Chapter 8: Conclusion, Limitations &amp; Future Scope
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">8.1 Synthesis of Research Findings</h3>
            <p>
              This research establishes an end-to-end, empirically validated framework proving that high predictive discrimination (
              <span className="font-mono tabular-nums">{pct(experiment.activeBaselineEval.accuracy)}</span> accuracy, ROC-AUC{' '}
              <span className="font-mono tabular-nums">{experiment.activeBaselineEval.rocAuc.toFixed(3)}</span>) in unmitigated credit scoring coexists with measurable demographic disparity (baseline DI ={' '}
              <span className="font-mono tabular-nums">{baseAudit.disparateImpact.toFixed(3)}</span> on {activeAttrMeta.label}). Confirming RQ3, Fairness Through Unawareness leaves proxy bias intact, whereas Kamiran–Calders Reweighing and Zero-Leakage Group Threshold Optimization elevate Disparate Impact to{' '}
              <span className="font-mono tabular-nums">{mitAudit.disparateImpact.toFixed(3)}</span> while sustaining held-out accuracy at{' '}
              <span className="font-mono tabular-nums">{pct(experiment.activeMitigatedEval.accuracy)}</span>.
            </p>
            <h3 className="text-base font-semibold text-slate-900 pt-2">8.2 Limitations &amp; Future Directions</h3>
            <p>
              Key limitations include single-attribute binary grouping rather than full intersectional strata, legal constraints surrounding inference-time attribute usage in post-processing (addressed via Reweighing), and static cross-sectional evaluation without longitudinal default feedback. Future work will extend this architecture to Cartesian intersectional Differential Fairness, adversarial debiasing neural representations, monotonic gradient-boosted ensembles (XGBoost/LightGBM with TreeSHAP), and multi-year delayed-impact credit simulations.
            </p>
          </div>
        </section>

        {/* REFERENCES */}
        <section id="doc-refs" className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">References</h2>
          <ol className="list-decimal pl-5 space-y-2 text-xs text-slate-700 leading-relaxed">
            {REFERENCES_FULL.map((ref, idx) => (
              <li key={idx}>{ref}</li>
            ))}
          </ol>
        </section>

        {/* APPENDIX A: REPRESENTATIVE DATASET EXTRACT */}
        <section id="doc-appa" className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Appendix A: Representative Loan Dataset Extract (Table A.1)
          </h2>
          <p className="text-xs text-slate-600">
            Twelve stratified applicant records extracted from <strong>{summary.sourceLabel}</strong> (N = {summary.totalRecords}).
          </p>
          <div className="overflow-x-auto print-avoid-break">
            <table className="w-full text-left border-collapse text-xs border border-slate-300">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-300 text-slate-700">
                  <th className="p-2 border-r border-slate-200">Loan ID</th>
                  <th className="p-2 border-r border-slate-200">Gender</th>
                  <th className="p-2 border-r border-slate-200">Area</th>
                  <th className="p-2 border-r border-slate-200">Marital</th>
                  <th className="p-2 border-r border-slate-200">Age</th>
                  <th className="p-2 text-right border-r border-slate-200">Income</th>
                  <th className="p-2 text-right border-r border-slate-200">Loan</th>
                  <th className="p-2 text-right border-r border-slate-200">CIBIL</th>
                  <th className="p-2 text-right border-r border-slate-200">DTI</th>
                  <th className="p-2 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                {sampleRecords.map((r) => (
                  <tr key={r.id}>
                    <td className="p-2 border-r border-slate-200">{r.id}</td>
                    <td className="p-2 font-sans border-r border-slate-200">{r.gender}</td>
                    <td className="p-2 font-sans border-r border-slate-200">{r.propertyArea}</td>
                    <td className="p-2 font-sans border-r border-slate-200">{r.maritalStatus}</td>
                    <td className="p-2 border-r border-slate-200">{r.ageGroup}</td>
                    <td className="p-2 text-right border-r border-slate-200">
                      ₹{r.applicantIncome.toLocaleString('en-IN')}
                    </td>
                    <td className="p-2 text-right border-r border-slate-200">₹{r.loanAmount.toFixed(1)}L</td>
                    <td className="p-2 text-right border-r border-slate-200">{r.cibilScore}</td>
                    <td className="p-2 text-right border-r border-slate-200">
                      {(r.debtToIncome * 100).toFixed(0)}%
                    </td>
                    <td className="p-2 text-right font-sans font-semibold">
                      {r.approved === 1 ? 'Approved' : 'Rejected'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* APPENDIX B: MATHEMATICAL PROOFS */}
        <section className="print-page-break space-y-4 border-b border-slate-200 pb-10">
          <h2 className="text-xl font-bold text-slate-900 uppercase">
            Appendix B: Mathematical Proofs &amp; Fairness Identities
          </h2>
          <div className="space-y-3 text-sm text-justify">
            <h3 className="text-base font-semibold text-slate-900">
              B.1 Proof of Statistical Independence Under Kamiran–Calders Reweighing
            </h3>
            <p>
              Assigning each training record in contingency cell (A=a, Y=y) the exact weight W(a, y) = [P_obs(A=a) · P_obs(Y=y)] / P_obs(A=a, Y=y) preserves total sample mass N while decoupling group membership from target approval:
            </p>
            <div className="text-xs font-mono bg-slate-50 border border-slate-200 rounded-md p-4 leading-relaxed print-avoid-break">
              <p>Σ N_(a,y) · W(a,y) = N · Σ P_obs(A=a)·P_obs(Y=y) = N</p>
              <p>P_W(A=a, Y=y) = [N_(a,y) · W(a,y)] / N = P_obs(A=a) · P_obs(Y=y)</p>
              <p>⇒ P_W(Y=1 | A=unpriv) = P_obs(Y=1) = P_W(Y=1 | A=priv)  ⇒  SPD_W = 0.000, DI_W = 1.000</p>
            </div>
            <h3 className="text-base font-semibold text-slate-900 pt-2">
              B.2 Bayes Identity Linking Calibration, Base Rates &amp; Error Parity
            </h3>
            <div className="text-xs font-mono bg-slate-50 border border-slate-200 rounded-md p-4 leading-relaxed print-avoid-break">
              <p>FPR_g = [ p_g / (1 − p_g) ] · [ (1 − PPV_g) / PPV_g ] · TPR_g</p>
            </div>
            <p>
              Whenever true base rates p_g differ across demographic groups, simultaneously enforcing equal Precision (PPV) and equal Recall (TPR) forces unequal False Positive Rates (FPR), algebraically proving why fairness criteria trade off against one another in credit scoring.
            </p>
          </div>
        </section>

        {/* APPENDIX C: VIVA VOCE Q&A */}
        <section
          id="doc-viva"
          className={`space-y-4 ${includeVivaInPrint ? 'print-page-break' : 'no-print'}`}
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-xl font-bold text-slate-900 uppercase">
                Appendix C: M.Sc. IT External Viva Voce Defense Q&amp;A Guide
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Twelve technical examiner defense questions and concise answers tailored to your project viva.
              </p>
            </div>
            <label className="no-print inline-flex items-center gap-2 text-xs text-slate-600 cursor-pointer shrink-0">
              <input
                type="checkbox"
                checked={includeVivaInPrint}
                onChange={(e) => setIncludeVivaInPrint(e.target.checked)}
                className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              Include in PDF Print
            </label>
          </div>

          <div className="divide-y divide-slate-200 border border-slate-200 rounded-md">
            {VIVA_QA_FULL.map((item, idx) => (
              <div key={idx} className="p-4 space-y-1.5 print-avoid-break">
                <p className="text-sm font-semibold text-slate-900">
                  Q{idx + 1}. {item.q}
                </p>
                <p className="text-xs text-slate-700 leading-relaxed">{item.a}</p>
              </div>
            ))}
          </div>

          <div className="no-print pt-4 flex flex-wrap justify-end gap-2.5">
            <button
              type="button"
              onClick={handlePrintPdf}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer"
            >
              <Printer className="w-3.5 h-3.5" />
              Print to PDF (~40-Page A4 Layout)
            </button>
            <button
              type="button"
              disabled={exportingWord}
              onClick={handleDownloadWord}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              {exportingWord ? 'Embedding Figures...' : 'Download Word (.doc)'}
            </button>
          </div>
        </section>
      </article>
    </div>
  );
};
