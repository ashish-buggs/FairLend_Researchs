import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Check } from 'lucide-react';
import {
  FairnessStatus,
  MitigationStrategy,
  ModelId,
  SensitiveAttribute,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';
import { MODEL_LABELS } from '../ml/models';

interface BiasAuditViewProps {
  activeModelId: ModelId;
  onSelectModel: (id: ModelId) => void;
  activeAttribute: SensitiveAttribute;
  onSelectAttribute: (attr: SensitiveAttribute) => void;
  activeMitigation: MitigationStrategy;
  onSelectMitigation: (strategy: MitigationStrategy) => void;
  experiment: FullExperimentBundle;
}

const ATTRS: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
const MODELS: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
}

function statusStyle(status: FairnessStatus): string {
  if (status === 'Fair') return 'text-emerald-700 font-semibold';
  if (status === 'Borderline') return 'text-amber-700 font-semibold';
  return 'text-red-700 font-semibold';
}

export const BiasAuditView: React.FC<BiasAuditViewProps> = ({
  activeModelId,
  onSelectModel,
  activeAttribute,
  onSelectAttribute,
  activeMitigation,
  onSelectMitigation,
  experiment,
}) => {
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const attrMeta = ATTRIBUTE_META[activeAttribute];

  // Subgroup comparison chart: Actual vs Baseline Predicted vs Mitigated Predicted
  const subgroupChartData = baseAudit.subgroups.map((sg, idx) => {
    const mitSg = mitAudit.subgroups[idx];
    return {
      group: sg.groupValue,
      actualRate: Number((sg.actualApprovalRate * 100).toFixed(1)),
      baselinePred: Number((sg.predictedApprovalRate * 100).toFixed(1)),
      mitigatedPred: Number(((mitSg?.predictedApprovalRate ?? sg.predictedApprovalRate) * 100).toFixed(1)),
      baselineTpr: Number((sg.tpr * 100).toFixed(1)),
    };
  });

  const activeMitLabel =
    experiment.mitigationRows.find((r) => r.strategy === activeMitigation)?.strategyLabel ||
    'Group Threshold Optimization';

  return (
    <div className="space-y-8">
      {/* Header & Controls */}
      <div className="border-b border-slate-200 pb-6 space-y-4">
        <div>
          <p className="text-xs font-medium text-slate-500">
            Algorithmic Fairness Diagnostics <span aria-hidden="true">·</span> EEOC 4/5ths Compliance &amp; Mitigation
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 mt-1">
            Multi-Attribute Bias Audit &amp; Debiasing Benchmark
          </h1>
          <p className="text-sm text-slate-600 mt-1.5 max-w-3xl leading-relaxed">
            Quantifies statistical parity, disparate impact, equal opportunity, and Chi-Square independence across protected cohorts, then evaluates Pre-Processing (Unawareness, Reweighing) and Post-Processing (Threshold Optimization) interventions.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-x-6 gap-y-3 pt-1">
          <div className="flex items-center gap-2.5">
            <span className="text-xs font-medium text-slate-500 whitespace-nowrap">Classifier</span>
            <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {MODELS.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onSelectModel(m)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeModelId === m
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {MODEL_LABELS[m]}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span className="text-xs font-medium text-slate-500 whitespace-nowrap">Focus Attribute</span>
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

      {/* Focused Attribute Before vs After Strip */}
      <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Disparate Impact (Unpriv / Priv)</p>
          <div className="flex items-baseline gap-2 font-mono tabular-nums">
            <span className={`text-2xl font-semibold ${statusStyle(baseAudit.status)}`}>
              {baseAudit.disparateImpact.toFixed(3)}
            </span>
            <span className="text-xs text-slate-400">→</span>
            <span className={`text-lg font-semibold ${statusStyle(mitAudit.status)}`}>
              {mitAudit.disparateImpact.toFixed(3)}
            </span>
          </div>
          <p className="text-xs text-slate-500">
            Baseline vs. {activeMitLabel.split(' ')[0]} · Target ≥ 0.800
          </p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Statistical Parity Diff (SPD)</p>
          <div className="flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-slate-900">
              {fmtSigned(baseAudit.statisticalParityDiff)}
            </span>
            <span className="text-xs text-slate-400">→</span>
            <span className="text-lg font-semibold text-blue-700">
              {fmtSigned(mitAudit.statisticalParityDiff)}
            </span>
          </div>
          <p className="text-xs text-slate-500">Ideal = 0.000 · Fair Band [−0.10, +0.10]</p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Equal Opportunity Diff (EOD)</p>
          <div className="flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-slate-900">
              {fmtSigned(baseAudit.equalOpportunityDiff)}
            </span>
            <span className="text-xs text-slate-400">→</span>
            <span className="text-lg font-semibold text-blue-700">
              {fmtSigned(mitAudit.equalOpportunityDiff)}
            </span>
          </div>
          <p className="text-xs text-slate-500">TPR Gap among truly qualified borrowers</p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Chi-Square Independence Test</p>
          <p className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
            p = {baseAudit.pValue < 0.001 ? '< 0.001' : baseAudit.pValue.toFixed(3)}
          </p>
          <p className="text-xs text-slate-500">
            χ² = <span className="font-mono tabular-nums">{baseAudit.chiSquare.toFixed(2)}</span> ·{' '}
            {baseAudit.pValue < 0.05 ? 'Statistically Significant Bias' : 'Not Significant (α = 0.05)'}
          </p>
        </div>
      </section>

      {/* Complete 4-Attribute Baseline Audit Matrix */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              01. Baseline Fairness Audit Across All Protected Attributes ({MODEL_LABELS[activeModelId]})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any row to focus detailed subgroup rates and mitigation calibration on that protected characteristic.
            </p>
          </div>
          <span className="text-xs text-slate-500">EEOC 4/5ths Threshold: DI ≥ 0.800</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                <th className="py-3 px-6">Protected Attribute</th>
                <th className="py-3 px-4">Privileged Rate</th>
                <th className="py-3 px-4">Unprivileged Rate</th>
                <th className="py-3 px-4 text-right">Disparate Impact</th>
                <th className="py-3 px-4 text-right">SPD</th>
                <th className="py-3 px-4 text-right">EOD</th>
                <th className="py-3 px-4 text-right">AOD</th>
                <th className="py-3 px-4 text-right">p-value</th>
                <th className="py-3 px-6 text-right">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-sm">
              {ATTRS.map((attr) => {
                const a = experiment.auditsByAttributeBaseline[attr];
                const selected = attr === activeAttribute;
                return (
                  <tr
                    key={attr}
                    onClick={() => onSelectAttribute(attr)}
                    className={`cursor-pointer transition-colors ${
                      selected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3.5 px-6 font-medium text-slate-900">
                      {a.attributeLabel}
                      {selected && <span className="text-xs text-blue-700 ml-2">· Focused</span>}
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">
                      {a.privilegedLabel}{' '}
                      <span className="font-mono tabular-nums font-medium text-slate-900">
                        ({fmtPct(a.privilegedRate)})
                      </span>
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">
                      {a.unprivilegedLabel}{' '}
                      <span className="font-mono tabular-nums font-medium text-slate-900">
                        ({fmtPct(a.unprivilegedRate)})
                      </span>
                    </td>
                    <td className={`py-3.5 px-4 text-right font-mono tabular-nums ${statusStyle(a.status)}`}>
                      {a.disparateImpact.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtSigned(a.statisticalParityDiff)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtSigned(a.equalOpportunityDiff)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtSigned(a.averageOddsDiff)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-600">
                      {a.pValue < 0.001 ? '< 0.001' : a.pValue.toFixed(3)}
                    </td>
                    <td className={`py-3.5 px-6 text-right text-xs ${statusStyle(a.status)}`}>
                      {a.status}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two Charts: Subgroup Disparity Bar Chart + Accuracy-Fairness Tradeoff */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              02. Subgroup Approval Rates: {attrMeta.label}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compares ground-truth historical rate, baseline model predictions, and mitigated predictions ({activeMitLabel}).
            </p>
          </div>
          <div className="flex-1 min-h-[280px]">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={subgroupChartData} margin={{ top: 10, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="group" tick={{ fontSize: 12, fill: '#334155' }} />
                <YAxis
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
                />
                <Tooltip
                  formatter={(v: unknown) => [`${v}%`]}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                <Bar dataKey="actualRate" name="Historical Truth" fill="#94a3b8" radius={[3, 3, 0, 0]} barSize={22} />
                <Bar dataKey="baselinePred" name="Baseline Model" fill="#b91c1c" radius={[3, 3, 0, 0]} barSize={22} />
                <Bar dataKey="mitigatedPred" name="Mitigated Model" fill="#1d4ed8" radius={[3, 3, 0, 0]} barSize={22} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              03. Accuracy–Fairness Trade-Off Curve ({attrMeta.label})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Tracks Test Accuracy (%) vs. Disparate Impact Ratio as post-processing threshold calibration increases (dashed green line = 0.80 EEOC rule).
            </p>
          </div>
          <div className="flex-1 min-h-[280px]">
            <ResponsiveContainer width="100%" height={280}>
              <ComposedChart data={experiment.tradeoffCurve} margin={{ top: 10, right: 16, left: -8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="shift" tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }} />
                <YAxis
                  yAxisId="left"
                  domain={[50, 100]}
                  unit="%"
                  tick={{ fontSize: 11, fill: '#1d4ed8', fontFamily: 'IBM Plex Mono' }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  domain={[0.4, 1.25]}
                  tick={{ fontSize: 11, fill: '#15803d', fontFamily: 'IBM Plex Mono' }}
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
                <ReferenceLine
                  yAxisId="right"
                  y={0.8}
                  stroke="#15803d"
                  strokeDasharray="4 4"
                  label={{ value: 'DI 0.80 Rule', position: 'insideTopRight', fontSize: 10, fill: '#15803d' }}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="accuracy"
                  name="Test Accuracy (%)"
                  stroke="#1d4ed8"
                  strokeWidth={2.4}
                  dot={{ r: 3 }}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="disparateImpact"
                  name="Disparate Impact Ratio"
                  stroke="#15803d"
                  strokeWidth={2.4}
                  dot={{ r: 3 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Mitigation Strategy Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              04. Pre-Processing vs. Post-Processing Bias Mitigation Benchmark ({attrMeta.label})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select a mitigation strategy below to apply it across the Counterfactual Simulator and sync it into Chapter 4 of your M.Sc. IT report.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            Calibrated Thresholds: Priv {experiment.activeMitigatedEval.thresholds.privileged.toFixed(2)} / Unpriv{' '}
            {experiment.activeMitigatedEval.thresholds.unprivileged.toFixed(2)}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                <th className="py-3 px-6">Mitigation Strategy</th>
                <th className="py-3 px-4">Stage</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
                <th className="py-3 px-4 text-right">ROC-AUC</th>
                <th className="py-3 px-4 text-right">Disparate Impact</th>
                <th className="py-3 px-4 text-right">SPD</th>
                <th className="py-3 px-4 text-right">EOD</th>
                <th className="py-3 px-6 text-right">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-sm">
              {experiment.mitigationRows.map((row) => {
                const isSelected =
                  row.strategy === activeMitigation ||
                  (activeMitigation === 'baseline' && row.strategy === 'threshold_optimization');
                const isSelectable = row.strategy !== 'baseline';
                return (
                  <tr
                    key={row.strategy}
                    onClick={() => isSelectable && onSelectMitigation(row.strategy)}
                    className={`${isSelectable ? 'cursor-pointer' : ''} transition-colors ${
                      isSelected && isSelectable ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3.5 px-6 font-medium text-slate-900">
                      <div className="flex items-center gap-2.5">
                        {isSelectable ? (
                          <span
                            className={`w-4 h-4 rounded-sm border flex items-center justify-center shrink-0 ${
                              isSelected
                                ? 'bg-blue-700 border-blue-700 text-white'
                                : 'border-slate-300 bg-white'
                            }`}
                          >
                            {isSelected && <Check className="w-3 h-3" />}
                          </span>
                        ) : (
                          <span className="w-4 h-4 shrink-0" />
                        )}
                        <span>{row.strategyLabel}</span>
                      </div>
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">{row.stage}</td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {fmtPct(row.accuracy)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtPct(row.f1Score)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.rocAuc.toFixed(3)}
                    </td>
                    <td className={`py-3.5 px-4 text-right font-mono tabular-nums ${statusStyle(row.status)}`}>
                      {row.disparateImpact.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtSigned(row.statisticalParityDiff)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {fmtSigned(row.equalOpportunityDiff)}
                    </td>
                    <td className={`py-3.5 px-6 text-right text-xs ${statusStyle(row.status)}`}>
                      {row.status}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
