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
import { DatasetSummary, ModelId } from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';

interface OverviewModelLabProps {
  activeModelId: ModelId;
  onSelectModel: (id: ModelId) => void;
  summary: DatasetSummary;
  experiment: FullExperimentBundle;
  onNavigate: (tab: 'predictor' | 'bias' | 'overview' | 'dataset') => void;
}

const MODEL_IDS: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];

function fmtPct(v: number, d = 1): string {
  return `${(v * 100).toFixed(d)}%`;
}

export const OverviewModelLab: React.FC<OverviewModelLabProps> = ({
  activeModelId,
  onSelectModel,
  summary,
  experiment,
  onNavigate,
}) => {
  const activeEval = experiment.activeBaselineEval;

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

  const importanceData = activeEval.featureImportances.slice(0, 8).map((item) => ({
    name: item.label.replace(' (Protected)', ''),
    importance: Number((item.importance * 100).toFixed(1)),
    isProtected: item.isProtected,
  }));

  return (
    <div className="space-y-6">
      {/* Clean Header */}
      <div className="border-b border-slate-200 pb-5 flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Model Lab</h1>
          <p className="text-sm text-slate-600">
            Compare loan approval classifiers and inspect the top factors driving predictions.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('bias')}
          className="inline-flex items-center gap-2 self-start sm:self-auto px-4 py-2 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          Inspect Bias Audit
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Classifier Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Classifier Comparison</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select a model to inspect its ROC curve and feature importance ({summary.testCount} test records).
            </p>
          </div>
          <span className="text-xs text-slate-500 whitespace-nowrap">
            {summary.totalRecords} Total Records
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-3 px-6">Model</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
                <th className="py-3 px-6 text-right">ROC-AUC</th>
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
                    <td className="py-3.5 px-6 text-right font-mono tabular-nums font-medium text-slate-900">
                      {m.rocAuc.toFixed(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two Clean Charts: ROC Curve + Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">ROC Curve Comparison</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Higher curve area indicates stronger approval ranking across thresholds.
            </p>
          </div>
          <div className="flex-1 min-h-[260px]">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={rocGrid} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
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
                  name={`Logistic Reg (${experiment.modelEvaluations.logistic_regression.rocAuc.toFixed(2)})`}
                  stroke="#1d4ed8"
                  strokeWidth={activeModelId === 'logistic_regression' ? 2.6 : 1.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="forest"
                  name={`Random Forest (${experiment.modelEvaluations.random_forest.rocAuc.toFixed(2)})`}
                  stroke="#0f766e"
                  strokeWidth={activeModelId === 'random_forest' ? 2.6 : 1.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="tree"
                  name={`Decision Tree (${experiment.modelEvaluations.decision_tree.rocAuc.toFixed(2)})`}
                  stroke="#b45309"
                  strokeWidth={activeModelId === 'decision_tree' ? 2.6 : 1.5}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="chance"
                  name="Random"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  strokeWidth={1.2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Top Feature Drivers ({activeEval.modelName})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Blue bars show financial signals; red bars highlight protected demographic attributes.
            </p>
          </div>
          <div className="flex-1 min-h-[260px]">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart
                data={importanceData}
                layout="vertical"
                margin={{ top: 4, right: 18, left: 10, bottom: 4 }}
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
                  width={132}
                  tick={{ fontSize: 11, fill: '#334155' }}
                />
                <Tooltip
                  formatter={(val: unknown) => [`${val}%`, 'Weight']}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Bar dataKey="importance" radius={[0, 4, 4, 0]} barSize={16}>
                  {importanceData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.isProtected ? '#b91c1c' : '#1e40af'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
};
