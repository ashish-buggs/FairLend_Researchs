import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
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

const STRATEGY_DESCRIPTIONS: Record<MitigationStrategy, string> = {
  baseline: 'Unadjusted model predictions with no fairness intervention.',
  unawareness: 'Removes the protected column during training (often leaves proxy bias).',
  reweighing: 'Rebalances training record weights before fitting the classifier.',
  threshold_optimization: 'Calibrates group approval cutoffs to meet the 0.80 fairness rule.',
};

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function statusTextColor(status: FairnessStatus): string {
  if (status === 'Fair') return 'text-emerald-700';
  if (status === 'Borderline') return 'text-amber-700';
  return 'text-red-700';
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

  const subgroupChartData = baseAudit.subgroups.map((sg, idx) => {
    const mitSg = mitAudit.subgroups[idx];
    return {
      group: sg.groupValue,
      baseline: Number((sg.predictedApprovalRate * 100).toFixed(1)),
      mitigated: Number(((mitSg?.predictedApprovalRate ?? sg.predictedApprovalRate) * 100).toFixed(1)),
    };
  });

  const selectableStrategies = experiment.mitigationRows.filter((r) => r.strategy !== 'baseline');

  return (
    <div className="space-y-6">
      {/* Clean Header & Inline Controls */}
      <div className="border-b border-slate-200 pb-5 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Bias Audit</h1>
          <p className="text-sm text-slate-600">
            Check loan approval fairness across demographic groups and apply a mitigation strategy.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {ATTRS.map((attr) => (
              <button
                key={attr}
                type="button"
                onClick={() => onSelectAttribute(attr)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  activeAttribute === attr
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {ATTRIBUTE_META[attr].label}
              </button>
            ))}
          </div>

          <select
            aria-label="Select Classifier Model"
            value={activeModelId}
            onChange={(e) => onSelectModel(e.target.value as ModelId)}
            className="px-3 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600 cursor-pointer"
          >
            {MODELS.map((m) => (
              <option key={m} value={m}>
                {MODEL_LABELS[m]}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Main 2-Column Workspace: Approval Rate Chart + Mitigation Selector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Subgroup Bar Chart */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Approval Rates by {attrMeta.label}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compares baseline predictions against the selected fairness fix.
            </p>
          </div>
          <div className="flex-1 min-h-[260px]">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={subgroupChartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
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
                <Bar dataKey="baseline" name="Baseline" fill="#cbd5e1" radius={[4, 4, 0, 0]} barSize={28} />
                <Bar dataKey="mitigated" name="After Fix" fill="#1d4ed8" radius={[4, 4, 0, 0]} barSize={28} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Mitigation Strategy Picker */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Fairness Mitigation</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Choose a method to reduce bias across the Loan Predictor.
            </p>
          </div>

          <div className="space-y-2.5 flex-1">
            {selectableStrategies.map((row) => {
              const isSelected =
                row.strategy === activeMitigation ||
                (activeMitigation === 'baseline' && row.strategy === 'threshold_optimization');
              return (
                <button
                  key={row.strategy}
                  type="button"
                  onClick={() => onSelectMitigation(row.strategy)}
                  className={`w-full text-left p-3.5 rounded-lg border transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-blue-50/70 border-blue-600'
                      : 'bg-white border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`w-4 h-4 rounded-sm border flex items-center justify-center shrink-0 ${
                          isSelected
                            ? 'bg-blue-700 border-blue-700 text-white'
                            : 'border-slate-300 bg-white'
                        }`}
                      >
                        {isSelected && <Check className="w-3 h-3" />}
                      </span>
                      <span className="text-sm font-medium text-slate-900">
                        {row.strategyLabel}
                      </span>
                    </div>
                    <span className={`text-xs font-semibold ${statusTextColor(row.status)}`}>
                      {row.status}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1.5 pl-6 leading-relaxed">
                    {STRATEGY_DESCRIPTIONS[row.strategy]}
                  </p>
                  <div className="flex items-center gap-4 mt-2 pl-6 text-xs font-mono tabular-nums text-slate-600">
                    <span>Score: {row.disparateImpact.toFixed(2)}</span>
                    <span>Accuracy: {fmtPct(row.accuracy)}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>

      {/* Compact All-Attributes Overview */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            All Protected Attributes Overview
          </h2>
          <span className="text-xs text-slate-500">Click a row to inspect</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-6">Attribute</th>
                <th className="py-2.5 px-4">Higher Rate Group</th>
                <th className="py-2.5 px-4">Lower Rate Group</th>
                <th className="py-2.5 px-4 text-right">Fairness Score</th>
                <th className="py-2.5 px-6 text-right">Status</th>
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
                    <td className="py-3 px-6 font-medium text-slate-900">{a.attributeLabel}</td>
                    <td className="py-3 px-4 text-xs text-slate-600">
                      {a.privilegedLabel}{' '}
                      <span className="font-mono tabular-nums text-slate-900 font-medium">
                        ({fmtPct(a.privilegedRate)})
                      </span>
                    </td>
                    <td className="py-3 px-4 text-xs text-slate-600">
                      {a.unprivilegedLabel}{' '}
                      <span className="font-mono tabular-nums text-slate-900 font-medium">
                        ({fmtPct(a.unprivilegedRate)})
                      </span>
                    </td>
                    <td className={`py-3 px-4 text-right font-mono tabular-nums font-semibold ${statusTextColor(a.status)}`}>
                      {a.disparateImpact.toFixed(2)}
                    </td>
                    <td className={`py-3 px-6 text-right text-xs font-semibold ${statusTextColor(a.status)}`}>
                      {a.status}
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
