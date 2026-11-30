import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight, Check } from 'lucide-react';
import {
  DatasetPreset,
  DatasetSummary,
  ModelId,
  SensitiveAttribute,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';

interface OverviewModelLabProps {
  datasetPreset: DatasetPreset;
  isCustomDataset: boolean;
  onChangePreset: (preset: DatasetPreset) => void;
  activeModelId: ModelId;
  onSelectModel: (id: ModelId) => void;
  activeAttribute: SensitiveAttribute;
  onSelectAttribute: (attr: SensitiveAttribute) => void;
  summary: DatasetSummary;
  experiment: FullExperimentBundle;
  onNavigate: (tab: 'overview' | 'bias' | 'predictor' | 'dataset' | 'drive') => void;
}

const MODEL_IDS: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
const ATTRS: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];

function fmtPct(v: number, d = 1): string {
  return `${(v * 100).toFixed(d)}%`;
}

export const OverviewModelLab: React.FC<OverviewModelLabProps> = ({
  datasetPreset,
  isCustomDataset,
  onChangePreset,
  activeModelId,
  onSelectModel,
  activeAttribute,
  onSelectAttribute,
  summary,
  experiment,
  onNavigate,
}) => {
  const activeEval = experiment.activeBaselineEval;
  const mitigatedEval = experiment.activeMitigatedEval;
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const cm = activeEval.confusionMatrix;

  // Build unified ROC chart points on an FPR grid (0.00 to 1.00)
  const rocGrid = Array.from({ length: 21 }, (_, idx) => {
    const fprTarget = idx / 20;
    const interp = (mId: ModelId) => {
      const pts = experiment.modelEvaluations[mId].rocCurve;
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].fpr >= fprTarget) {
          const prev = pts[i - 1];
          const curr = pts[i];
          const span = curr.fpr - prev.fpr;
          if (span <= 1e-6) return curr.tpr;
          const t = (fprTarget - prev.fpr) / span;
          return prev.tpr + t * (curr.tpr - prev.tpr);
        }
      }
      return 1;
    };
    return {
      fpr: Number(fprTarget.toFixed(2)),
      logistic: Number(interp('logistic_regression').toFixed(3)),
      tree: Number(interp('decision_tree').toFixed(3)),
      forest: Number(interp('random_forest').toFixed(3)),
      chance: Number(fprTarget.toFixed(2)),
    };
  });

  const importanceData = activeEval.featureImportances.slice(0, 9).map((item) => ({
    name: item.label.replace(' (Protected)', ''),
    importance: Number((item.importance * 100).toFixed(1)),
    isProtected: item.isProtected,
  }));

  const statusColor = (status: string) =>
    status === 'Fair'
      ? 'text-emerald-700'
      : status === 'Borderline'
      ? 'text-amber-700'
      : 'text-red-700';

  return (
    <div className="space-y-8">
      {/* Research Context & Experiment Controls */}
      <div className="flex flex-col gap-5 border-b border-slate-200 pb-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <p className="text-xs font-medium text-slate-500">
              M.Sc. IT Semester III Research Workbench <span aria-hidden="true">·</span> University of Mumbai
            </p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Loan Approval Prediction &amp; Algorithmic Bias Lab
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Live supervised classification benchmarks paired with EEOC Disparate Impact auditing, proxy-bias verification, and pre/post-processing fairness mitigation across retail loan portfolios.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('bias')}
            className="inline-flex items-center gap-2 self-start lg:self-auto px-4 py-2 text-sm font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Inspect Full Bias Audit
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>

        {/* Workspace Parameter Bar */}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3 pt-2">
          <div className="flex items-center gap-2.5">
            <span className="text-xs font-medium text-slate-500 whitespace-nowrap">Dataset Regime</span>
            <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'historical', label: 'Historical Bias' },
                  { id: 'severe', label: 'Severe Redlining' },
                  { id: 'balanced', label: 'Balanced Control' },
                ] as { id: DatasetPreset; label: string }[]
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onChangePreset(opt.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    !isCustomDataset && datasetPreset === opt.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {isCustomDataset && (
              <span className="text-xs font-medium text-blue-700">
                Active: {summary.sourceLabel}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2.5">
            <span className="text-xs font-medium text-slate-500 whitespace-nowrap">Audit Attribute</span>
            <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {ATTRS.map((attr) => (
                <button
                  key={attr}
                  type="button"
                  onClick={() => onSelectAttribute(attr)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeAttribute === attr
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {ATTRIBUTE_META[attr].label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* 4-Column Quantitative KPI Strip (Single Flat Elevation, Hairline Dividers) */}
      <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Active Classifier Accuracy</p>
          <p className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {fmtPct(activeEval.accuracy)}
          </p>
          <p className="text-xs text-slate-500">
            {activeEval.modelName} <span aria-hidden="true">·</span> ROC-AUC{' '}
            <span className="font-mono tabular-nums text-slate-700">{activeEval.rocAuc.toFixed(3)}</span>
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">
            Baseline Disparate Impact ({ATTRIBUTE_META[activeAttribute].label})
          </p>
          <p className={`text-2xl font-semibold font-mono tabular-nums ${statusColor(baseAudit.status)}`}>
            {baseAudit.disparateImpact.toFixed(3)}
          </p>
          <p className="text-xs text-slate-500">
            Verdict: <span className={`font-semibold ${statusColor(baseAudit.status)}`}>{baseAudit.status}</span>{' '}
            <span aria-hidden="true">·</span> EEOC Rule ≥ 0.800
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Mitigated Disparate Impact</p>
          <p className={`text-2xl font-semibold font-mono tabular-nums ${statusColor(mitAudit.status)}`}>
            {mitAudit.disparateImpact.toFixed(3)}
          </p>
          <p className="text-xs text-slate-500">
            Post-Mitigation Acc{' '}
            <span className="font-mono tabular-nums text-slate-700">{fmtPct(mitigatedEval.accuracy)}</span>{' '}
            <span aria-hidden="true">·</span> {mitAudit.status}
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Evaluated Dataset Split</p>
          <p className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {summary.totalRecords}
          </p>
          <p className="text-xs text-slate-500">
            <span className="font-mono tabular-nums">{summary.trainCount}</span> Train /{' '}
            <span className="font-mono tabular-nums">{summary.testCount}</span> Test{' '}
            <span aria-hidden="true">·</span> {fmtPct(summary.overallApprovalRate)} Base Approval
          </p>
        </div>
      </section>

      {/* Model Comparison Benchmark Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              01. Supervised Classifier Benchmark (Held-Out Test Set, n = {summary.testCount})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select any classifier row to inspect its ROC curve, confusion matrix, feature weights, and fairness audit.
            </p>
          </div>
          <span className="text-xs text-slate-500">Stratified 80:20 Split · Deterministic Seed</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                <th className="py-3 px-6">Classifier Model</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
                <th className="py-3 px-4 text-right">ROC-AUC</th>
                <th className="py-3 px-4 text-right">Log-Loss</th>
                <th className="py-3 px-6 text-right">Approval Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-sm">
              {MODEL_IDS.map((mId) => {
                const m = experiment.modelEvaluations[mId];
                const isSelected = mId === activeModelId;
                return (
                  <tr
                    key={mId}
                    onClick={() => onSelectModel(mId)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3.5 px-6 font-medium text-slate-900">
                      <div className="flex items-center gap-2.5">
                        <span
                          className={`w-4 h-4 rounded-sm border flex items-center justify-center shrink-0 ${
                            isSelected
                              ? 'bg-blue-700 border-blue-700 text-white'
                              : 'border-slate-300 bg-white'
                          }`}
                        >
                          {isSelected && <Check className="w-3 h-3" />}
                        </span>
                        <span>{m.modelName}</span>
                        {isSelected && (
                          <span className="text-xs font-medium text-blue-700">· Active</span>
                        )}
                      </div>
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums font-medium text-slate-900">
                      {fmtPct(m.accuracy)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtPct(m.precision)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtPct(m.recall)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtPct(m.f1Score)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums font-medium text-slate-900">
                      {m.rocAuc.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-600">
                      {m.logLoss.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-6 text-right font-mono tabular-nums text-slate-700">
                      {fmtPct(m.approvalRate)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-Column Analytical Charts: ROC Curve + Feature Importance & Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* ROC Curve Comparison */}
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              02. Receiver Operating Characteristic (ROC) Comparison
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              True Positive Rate vs. False Positive Rate across probability cutoffs (higher area indicates stronger credit ranking).
            </p>
          </div>
          <div className="flex-1 min-h-[280px]">
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={rocGrid} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                <Line
                  type="monotone"
                  dataKey="logistic"
                  name={`Logistic Reg (AUC ${experiment.modelEvaluations.logistic_regression.rocAuc.toFixed(2)})`}
                  stroke="#1d4ed8"
                  strokeWidth={activeModelId === 'logistic_regression' ? 2.8 : 1.6}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="forest"
                  name={`Random Forest (AUC ${experiment.modelEvaluations.random_forest.rocAuc.toFixed(2)})`}
                  stroke="#0f766e"
                  strokeWidth={activeModelId === 'random_forest' ? 2.8 : 1.6}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="tree"
                  name={`Decision Tree (AUC ${experiment.modelEvaluations.decision_tree.rocAuc.toFixed(2)})`}
                  stroke="#b45309"
                  strokeWidth={activeModelId === 'decision_tree' ? 2.8 : 1.6}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="chance"
                  name="Random Baseline"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  strokeWidth={1.2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Feature Importances & Confusion Matrix */}
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between gap-6">
          <div>
            <div className="flex items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  03. Feature Importance Profile ({activeEval.modelName})
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Slate bars denote financial/credit merit signals; crimson bars flag protected demographic attributes influencing baseline decisions.
                </p>
              </div>
            </div>
            <div className="h-[210px]">
              <ResponsiveContainer width="100%" height={210}>
                <BarChart
                  data={importanceData}
                  layout="vertical"
                  margin={{ top: 0, right: 18, left: 10, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                  <XAxis
                    type="number"
                    unit="%"
                    tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={136}
                    tick={{ fontSize: 11, fill: '#334155' }}
                  />
                  <Tooltip
                    formatter={(val: unknown) => [`${val}%`, 'Normalized Weight']}
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#cbd5e1',
                      borderRadius: '6px',
                      fontSize: '12px',
                      fontFamily: 'IBM Plex Mono',
                    }}
                  />
                  <Bar dataKey="importance" radius={[0, 3, 3, 0]} barSize={14}>
                    {importanceData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.isProtected ? '#b91c1c' : '#1e40af'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Flat Confusion Matrix Grid */}
          <div className="border-t border-slate-200 pt-4">
            <div className="flex items-center justify-between mb-2.5">
              <h3 className="text-xs font-semibold text-slate-700">
                Confusion Matrix (Test Set, n = {summary.testCount})
              </h3>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                Specificity {fmtPct(activeEval.specificity)} · Recall {fmtPct(activeEval.recall)}
              </span>
            </div>
            <div className="grid grid-cols-3 text-xs border border-slate-200 rounded-md overflow-hidden">
              <div className="bg-slate-50 p-2.5 font-medium text-slate-500 border-b border-r border-slate-200">
                Actual \ Predicted
              </div>
              <div className="bg-slate-50 p-2.5 font-medium text-slate-700 text-right border-b border-r border-slate-200">
                Pred: Approved (1)
              </div>
              <div className="bg-slate-50 p-2.5 font-medium text-slate-700 text-right border-b border-slate-200">
                Pred: Rejected (0)
              </div>

              <div className="bg-slate-50 p-2.5 font-medium text-slate-700 border-b border-r border-slate-200">
                Actual: Approved (1)
              </div>
              <div className="p-2.5 text-right bg-emerald-50/50 border-b border-r border-slate-200">
                <span className="font-mono tabular-nums font-semibold text-emerald-800">{cm.tp}</span>
                <span className="text-slate-500 ml-1.5">TP</span>
              </div>
              <div className="p-2.5 text-right bg-amber-50/40 border-b border-slate-200">
                <span className="font-mono tabular-nums font-semibold text-amber-800">{cm.fn}</span>
                <span className="text-slate-500 ml-1.5">FN</span>
              </div>

              <div className="bg-slate-50 p-2.5 font-medium text-slate-700 border-r border-slate-200">
                Actual: Rejected (0)
              </div>
              <div className="p-2.5 text-right bg-red-50/40 border-r border-slate-200">
                <span className="font-mono tabular-nums font-semibold text-red-800">{cm.fp}</span>
                <span className="text-slate-500 ml-1.5">FP</span>
              </div>
              <div className="p-2.5 text-right bg-emerald-50/50">
                <span className="font-mono tabular-nums font-semibold text-emerald-800">{cm.tn}</span>
                <span className="text-slate-500 ml-1.5">TN</span>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
