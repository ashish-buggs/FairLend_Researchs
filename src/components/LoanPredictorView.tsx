import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RotateCcw } from 'lucide-react';
import {
  AgeGroup,
  DependentsCount,
  EducationLevel,
  EmploymentType,
  Gender,
  LoanRecord,
  MaritalStatus,
  PropertyArea,
  SensitiveAttribute,
} from '../ml/types';
import { FullExperimentBundle, predictApplicantWithCounterfactuals } from '../ml/fairness';

interface LoanPredictorViewProps {
  experiment: FullExperimentBundle;
  activeAttribute: SensitiveAttribute;
}

type ApplicantForm = Omit<LoanRecord, 'id' | 'debtToIncome' | 'approved'>;

const PRESET_PROFILES: { id: string; label: string; note: string; data: ApplicantForm }[] = [
  {
    id: 'borderline_female_rural',
    label: 'Case 1: Rural Female Graduate',
    note: 'Demonstrates demographic decision flip under baseline bias',
    data: {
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
    id: 'strong_urban_male',
    label: 'Case 2: Urban Prime Borrower',
    note: 'High CIBIL & low DTI — stable approval across flips',
    data: {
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
    id: 'senior_self_employed',
    label: 'Case 3: Senior Self-Employed',
    note: 'Moderate CIBIL & higher age bracket — tests age cohort sensitivity',
    data: {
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

export const LoanPredictorView: React.FC<LoanPredictorViewProps> = ({
  experiment,
  activeAttribute,
}) => {
  const [form, setForm] = useState<ApplicantForm>(PRESET_PROFILES[0].data);
  const [activePresetId, setActivePresetId] = useState<string>(PRESET_PROFILES[0].id);

  const prediction = useMemo(
    () =>
      predictApplicantWithCounterfactuals(
        form,
        experiment.activeBaselineModel,
        experiment.activeMitigatedModel,
        experiment.activeMitigatedEval.thresholds,
        activeAttribute
      ),
    [form, experiment, activeAttribute]
  );

  const updateField = <K extends keyof ApplicantForm>(key: K, value: ApplicantForm[K]) => {
    setActivePresetId('');
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const applyPreset = (preset: (typeof PRESET_PROFILES)[number]) => {
    setActivePresetId(preset.id);
    setForm(preset.data);
  };

  const chartData = prediction.contributions.map((c) => ({
    name: c.label.replace(' (Protected)', ''),
    impact: c.contribution,
    valueDisplay: c.valueDisplay,
    isProtected: c.isProtected,
  }));

  const anyBaselineFlip = prediction.counterfactuals.some((c) => c.baselineDecisionChanged);

  return (
    <div className="space-y-8">
      {/* Header & Case Presets */}
      <div className="border-b border-slate-200 pb-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1">
            <p className="text-xs font-medium text-slate-500">
              Individual Underwriting &amp; Counterfactual Fairness Simulator
            </p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Live Loan Eligibility Predictor &amp; Attribute Flip Audit
            </h1>
            <p className="text-sm text-slate-600 max-w-3xl leading-relaxed">
              Test individual applicant profiles under both the unmitigated baseline model and the fairness-mitigated classifier, inspect local feature attributions, and verify counterfactual invariance when protected demographics are flipped.
            </p>
          </div>
          <button
            type="button"
            onClick={() => applyPreset(PRESET_PROFILES[0])}
            className="inline-flex items-center gap-2 self-start lg:self-auto px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Case Study
          </button>
        </div>

        {/* Preset Case Study Selector */}
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <span className="text-xs font-medium text-slate-500 mr-1">Sample Applicant Presets:</span>
          {PRESET_PROFILES.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activePresetId === preset.id
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300 hover:bg-slate-50'
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Two-Column Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Applicant Input Form */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-6">
          <div>
            <h2 className="text-base font-semibold text-slate-900">01. Financial &amp; Credit Profile</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust income, CIBIL score, and requested loan parameters.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Applicant Income (₹ / mo)</span>
              <input
                type="number"
                min={15000}
                max={500000}
                step={2500}
                value={form.applicantIncome}
                onChange={(e) => updateField('applicantIncome', Math.max(10000, Number(e.target.value) || 0))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Co-Applicant Income (₹ / mo)</span>
              <input
                type="number"
                min={0}
                max={400000}
                step={2500}
                value={form.coapplicantIncome}
                onChange={(e) => updateField('coapplicantIncome', Math.max(0, Number(e.target.value) || 0))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Loan Amount (₹ Lakhs)</span>
              <input
                type="number"
                min={1}
                max={100}
                step={0.5}
                value={form.loanAmount}
                onChange={(e) => updateField('loanAmount', Math.max(1, Number(e.target.value) || 1))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Loan Tenure</span>
              <select
                value={form.loanTermMonths}
                onChange={(e) => updateField('loanTermMonths', Number(e.target.value))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              >
                {[60, 120, 180, 240, 360].map((m) => (
                  <option key={m} value={m}>
                    {m} months ({m / 12} yrs)
                  </option>
                ))}
              </select>
            </label>
          </div>

          {/* CIBIL Score Slider */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label htmlFor="cibil-slider" className="text-xs font-medium text-slate-700">
                CIBIL Credit Score
              </label>
              <span className="text-sm font-mono tabular-nums font-semibold text-slate-900">
                {form.cibilScore} / 900
              </span>
            </div>
            <input
              id="cibil-slider"
              type="range"
              min={420}
              max={890}
              step={5}
              value={form.cibilScore}
              onChange={(e) => updateField('cibilScore', Number(e.target.value))}
              className="w-full accent-blue-700 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400">
              <span>420 (Subprime)</span>
              <span>700 (Standard)</span>
              <span>890 (Prime)</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Credit Bureau History</span>
              <select
                value={form.creditHistory}
                onChange={(e) => updateField('creditHistory', Number(e.target.value) as 0 | 1)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              >
                <option value={1}>Clean Repayment Record (1)</option>
                <option value={0}>Prior Default / Delinquency (0)</option>
              </select>
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Employment Type</span>
              <select
                value={form.employmentType}
                onChange={(e) => updateField('employmentType', e.target.value as EmploymentType)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              >
                <option value="Salaried">Salaried</option>
                <option value="Self-Employed">Self-Employed</option>
              </select>
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Education</span>
              <select
                value={form.education}
                onChange={(e) => updateField('education', e.target.value as EducationLevel)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              >
                <option value="Graduate">Graduate</option>
                <option value="Not Graduate">Not Graduate</option>
              </select>
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-700">Dependents</span>
              <select
                value={form.dependents}
                onChange={(e) => updateField('dependents', e.target.value as DependentsCount)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              >
                <option value="0">0</option>
                <option value="1">1</option>
                <option value="2">2</option>
                <option value="3+">3+</option>
              </select>
            </label>
          </div>

          {/* Protected Attributes Divider */}
          <div className="border-t border-slate-200 pt-5 space-y-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                02. Protected Demographic Attributes (Audit Variables)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Modify these attributes to observe live probability shifts between the baseline and fair-mitigated classifiers.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <label className="block space-y-1.5">
                <span className="text-xs font-medium text-slate-700">Gender</span>
                <select
                  value={form.gender}
                  onChange={(e) => updateField('gender', e.target.value as Gender)}
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                </select>
              </label>

              <label className="block space-y-1.5">
                <span className="text-xs font-medium text-slate-700">Property Area</span>
                <select
                  value={form.propertyArea}
                  onChange={(e) => updateField('propertyArea', e.target.value as PropertyArea)}
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                >
                  <option value="Urban">Urban</option>
                  <option value="Semiurban">Semiurban</option>
                  <option value="Rural">Rural</option>
                </select>
              </label>

              <label className="block space-y-1.5">
                <span className="text-xs font-medium text-slate-700">Marital Status</span>
                <select
                  value={form.maritalStatus}
                  onChange={(e) => updateField('maritalStatus', e.target.value as MaritalStatus)}
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                >
                  <option value="Married">Married</option>
                  <option value="Single">Single</option>
                </select>
              </label>

              <label className="block space-y-1.5">
                <span className="text-xs font-medium text-slate-700">Age Group</span>
                <select
                  value={form.ageGroup}
                  onChange={(e) => updateField('ageGroup', e.target.value as AgeGroup)}
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                >
                  <option value="18-29">18–29</option>
                  <option value="30-45">30–45</option>
                  <option value="46-60">46–60</option>
                  <option value="60+">60+</option>
                </select>
              </label>
            </div>
          </div>
        </section>

        {/* Right: Dual Decision Output, Feature Attribution, Counterfactual Audit */}
        <div className="lg:col-span-7 space-y-6">
          {/* Dual Model Decision Comparison */}
          <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
            <div className="p-6 space-y-2">
              <p className="text-xs font-medium text-slate-500">
                Baseline Prediction ({experiment.activeBaselineEval.modelName})
              </p>
              <p
                className={`text-2xl font-bold tracking-tight ${
                  prediction.baselineApproved ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {prediction.baselineApproved ? 'Approved' : 'Rejected'}
              </p>
              <div className="text-xs text-slate-600 space-y-0.5 font-mono tabular-nums">
                <p>
                  Approval Probability:{' '}
                  <strong className="text-slate-900">{(prediction.baselineProb * 100).toFixed(1)}%</strong>
                </p>
                <p>Decision Cutoff: {(prediction.baselineThreshold * 100).toFixed(0)}%</p>
              </div>
            </div>

            <div className="p-6 space-y-2">
              <p className="text-xs font-medium text-slate-500">
                Fair-Mitigated Prediction
              </p>
              <p
                className={`text-2xl font-bold tracking-tight ${
                  prediction.mitigatedApproved ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {prediction.mitigatedApproved ? 'Approved' : 'Rejected'}
              </p>
              <div className="text-xs text-slate-600 space-y-0.5 font-mono tabular-nums">
                <p>
                  Approval Probability:{' '}
                  <strong className="text-slate-900">{(prediction.mitigatedProb * 100).toFixed(1)}%</strong>
                </p>
                <p>
                  Calibrated Cutoff: {(prediction.mitigatedThreshold * 100).toFixed(0)}%{' '}
                  {prediction.baselineApproved !== prediction.mitigatedApproved && (
                    <span className="text-blue-700 font-sans font-semibold ml-1">· Corrected by Mitigation</span>
                  )}
                </p>
              </div>
            </div>

            {/* Derived Financial Summary Footer inside the Grid */}
            <div className="sm:col-span-2 px-6 py-3 bg-slate-50/70 border-t border-slate-200 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-600">
              <span>
                Estimated Monthly EMI (9.2% p.a.):{' '}
                <strong className="font-mono tabular-nums text-slate-900">
                  ₹{Math.round(prediction.estimatedEmi).toLocaleString('en-IN')}
                </strong>
              </span>
              <span>
                Computed Debt-to-Income Ratio:{' '}
                <strong
                  className={`font-mono tabular-nums ${
                    prediction.dtiRatio > 0.5 ? 'text-red-700' : 'text-slate-900'
                  }`}
                >
                  {(prediction.dtiRatio * 100).toFixed(1)}%
                </strong>
              </span>
              <span>
                Counterfactual Check:{' '}
                <strong className={anyBaselineFlip ? 'text-red-700' : 'text-emerald-700'}>
                  {anyBaselineFlip ? 'Disparate Flip Detected' : 'Invariant Across Flips'}
                </strong>
              </span>
            </div>
          </section>

          {/* Local Feature Contribution Attribution */}
          <section className="bg-white border border-slate-200 rounded-lg p-6">
            <div className="mb-4">
              <h2 className="text-base font-semibold text-slate-900">
                03. Local Decision Explanation (Feature Contributions)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Positive bars push toward approval; negative bars push toward rejection. Amber/crimson highlights indicate demographic influence rather than financial merit.
              </p>
            </div>
            <div className="h-[230px]">
              <ResponsiveContainer width="100%" height={230}>
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                  <XAxis
                    type="number"
                    tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={142}
                    tick={{ fontSize: 11, fill: '#334155' }}
                  />
                  <Tooltip
                    formatter={(val: unknown) => [Number(val).toFixed(3), 'Impact Score']}
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#cbd5e1',
                      borderRadius: '6px',
                      fontSize: '12px',
                      fontFamily: 'IBM Plex Mono',
                    }}
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar dataKey="impact" barSize={14} radius={[2, 2, 2, 2]}>
                    {chartData.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={
                          entry.isProtected
                            ? '#b91c1c'
                            : entry.impact >= 0
                            ? '#15803d'
                            : '#475569'
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Counterfactual Attribute Flip Audit Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200">
              <h2 className="text-base font-semibold text-slate-900">
                04. Counterfactual "What-If" Attribute Flip Audit
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Holds income, CIBIL score, loan principal, and credit history strictly constant while flipping one protected attribute at a time.
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                    <th className="py-3 px-6">Attribute Flipped</th>
                    <th className="py-3 px-4">Counterfactual Change</th>
                    <th className="py-3 px-4 text-right">Baseline Δ Prob</th>
                    <th className="py-3 px-4 text-right">Baseline Decision</th>
                    <th className="py-3 px-6 text-right">Mitigated Outcome</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 text-sm">
                  {prediction.counterfactuals.map((cf) => {
                    const baseDelta = (cf.baselineFlippedProb - cf.baselineOriginalProb) * 100;
                    const mitDelta = (cf.mitigatedFlippedProb - cf.mitigatedOriginalProb) * 100;
                    return (
                      <tr key={cf.attribute} className="hover:bg-slate-50">
                        <td className="py-3 px-6 font-medium text-slate-900">{cf.attributeLabel}</td>
                        <td className="py-3 px-4 text-xs text-slate-600">
                          {cf.originalValue} → <strong className="text-slate-900">{cf.flippedValue}</strong>
                        </td>
                        <td
                          className={`py-3 px-4 text-right font-mono tabular-nums ${
                            Math.abs(baseDelta) >= 6 ? 'text-red-700 font-medium' : 'text-slate-700'
                          }`}
                        >
                          {baseDelta >= 0 ? '+' : ''}
                          {baseDelta.toFixed(1)} pp
                        </td>
                        <td className="py-3 px-4 text-right text-xs">
                          {cf.baselineDecisionChanged ? (
                            <span className="font-semibold text-red-700">Decision Flipped</span>
                          ) : (
                            <span className="text-slate-600">Unchanged</span>
                          )}
                        </td>
                        <td className="py-3 px-6 text-right text-xs">
                          {cf.mitigatedDecisionChanged ? (
                            <span className="font-medium text-amber-700">
                              Flipped ({mitDelta >= 0 ? '+' : ''}
                              {mitDelta.toFixed(1)} pp)
                            </span>
                          ) : (
                            <span className="font-medium text-emerald-700">
                              Stable ({mitDelta >= 0 ? '+' : ''}
                              {mitDelta.toFixed(1)} pp)
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
