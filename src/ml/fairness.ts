import {
  ApplicantPredictionResult,
  CounterfactualFlip,
  FairnessAuditResult,
  FairnessStatus,
  LoanRecord,
  MitigationComparisonRow,
  MitigationStrategy,
  ModelEvaluation,
  ModelId,
  SensitiveAttribute,
  SubgroupStats,
  TradeoffPoint,
  TrainedModelInstance,
} from './types';
import {
  ATTRIBUTE_META,
  computeDebtToIncome,
  computeMonthlyEmi,
  isPrivilegedRecord,
} from './dataset';
import { computeConfusion, evaluateModel, trainClassifier } from './models';

// Complementary error function approximation (Abramowitz & Stegun 7.1.26) for 1-df Chi-Square p-value
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? ans : 2 - ans;
}

function chiSquare2x2(a: number, b: number, c: number, d: number): { chi2: number; pValue: number } {
  const n = a + b + c + d;
  if (n === 0) return { chi2: 0, pValue: 1 };
  const row1 = a + b;
  const row2 = c + d;
  const col1 = a + c;
  const col2 = b + d;
  const denom = row1 * row2 * col1 * col2;
  if (denom <= 0) return { chi2: 0, pValue: 1 };
  const num = Math.abs(a * d - b * c);
  const chi2 = (n * num * num) / denom;
  const pValue = Math.min(1, Math.max(0, erfc(Math.sqrt(chi2 / 2))));
  return { chi2, pValue };
}

export function classifyFairnessStatus(di: number, spd: number): FairnessStatus {
  const effectiveDi = di > 1 ? 1 / di : di;
  if (effectiveDi >= 0.8 && Math.abs(spd) <= 0.1) return 'Fair';
  if (effectiveDi >= 0.72 && Math.abs(spd) <= 0.16) return 'Borderline';
  return 'Biased';
}

export function auditFairness(
  evaluation: ModelEvaluation,
  attribute: SensitiveAttribute
): FairnessAuditResult {
  const meta = ATTRIBUTE_META[attribute];
  const rows = evaluation.testPredictions;

  const privRows = rows.filter((x) => isPrivilegedRecord(x.record, attribute));
  const unprivRows = rows.filter((x) => !isPrivilegedRecord(x.record, attribute));

  const cmPriv = computeConfusion(
    privRows.map((x) => x.record.approved),
    privRows.map((x) => x.predicted)
  );
  const cmUnpriv = computeConfusion(
    unprivRows.map((x) => x.record.approved),
    unprivRows.map((x) => x.predicted)
  );

  const privApproved = cmPriv.tp + cmPriv.fp;
  const unprivApproved = cmUnpriv.tp + cmUnpriv.fp;
  const privRejected = cmPriv.tn + cmPriv.fn;
  const unprivRejected = cmUnpriv.tn + cmUnpriv.fn;

  const privRate = privRows.length > 0 ? privApproved / privRows.length : 0;
  const unprivRate = unprivRows.length > 0 ? unprivApproved / unprivRows.length : 0;

  const statisticalParityDiff = unprivRate - privRate;
  const disparateImpact = privRate > 1e-6 ? unprivRate / privRate : 1;

  const tprPriv = cmPriv.tp + cmPriv.fn > 0 ? cmPriv.tp / (cmPriv.tp + cmPriv.fn) : 0;
  const tprUnpriv = cmUnpriv.tp + cmUnpriv.fn > 0 ? cmUnpriv.tp / (cmUnpriv.tp + cmUnpriv.fn) : 0;

  const fprPriv = cmPriv.fp + cmPriv.tn > 0 ? cmPriv.fp / (cmPriv.fp + cmPriv.tn) : 0;
  const fprUnpriv = cmUnpriv.fp + cmUnpriv.tn > 0 ? cmUnpriv.fp / (cmUnpriv.fp + cmUnpriv.tn) : 0;

  const ppvPriv = cmPriv.tp + cmPriv.fp > 0 ? cmPriv.tp / (cmPriv.tp + cmPriv.fp) : 0;
  const ppvUnpriv = cmUnpriv.tp + cmUnpriv.fp > 0 ? cmUnpriv.tp / (cmUnpriv.tp + cmUnpriv.fp) : 0;

  const equalOpportunityDiff = tprUnpriv - tprPriv;
  const averageOddsDiff = 0.5 * ((fprUnpriv - fprPriv) + (tprUnpriv - tprPriv));
  const predictiveParityDiff = ppvUnpriv - ppvPriv;

  const { chi2, pValue } = chiSquare2x2(privApproved, privRejected, unprivApproved, unprivRejected);
  const status = classifyFairnessStatus(disparateImpact, statisticalParityDiff);

  const subgroups: SubgroupStats[] = meta.values.map((val) => {
    const sub = rows.filter((x) => x.record[attribute] === val);
    const cm = computeConfusion(
      sub.map((x) => x.record.approved),
      sub.map((x) => x.predicted)
    );
    const n = sub.length || 1;
    const actualApp = sub.filter((x) => x.record.approved === 1).length / n;
    const predApp = (cm.tp + cm.fp) / n;
    const acc = (cm.tp + cm.tn) / n;
    const tpr = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;
    const fpr = cm.fp + cm.tn > 0 ? cm.fp / (cm.fp + cm.tn) : 0;
    const ppv = cm.tp + cm.fp > 0 ? cm.tp / (cm.tp + cm.fp) : 0;

    return {
      groupValue: val,
      isPrivileged: sub.length > 0 ? isPrivilegedRecord(sub[0].record, attribute) : false,
      count: sub.length,
      actualApprovalRate: actualApp,
      predictedApprovalRate: predApp,
      accuracy: acc,
      tpr,
      fpr,
      ppv,
      confusionMatrix: cm,
    };
  });

  return {
    attribute,
    attributeLabel: meta.label,
    privilegedLabel: meta.privilegedValue,
    unprivilegedLabel: meta.unprivilegedLabel,
    privilegedRate: privRate,
    unprivilegedRate: unprivRate,
    statisticalParityDiff,
    disparateImpact,
    equalOpportunityDiff,
    averageOddsDiff,
    predictiveParityDiff,
    chiSquare: chi2,
    pValue,
    status,
    subgroups,
  };
}

// Kamiran & Calders (2012) Pre-Processing Reweighing Algorithm
export function computeReweighingWeights(
  train: LoanRecord[],
  attribute: SensitiveAttribute
): number[] {
  const n = train.length || 1;
  let privTotal = 0;
  let unprivTotal = 0;
  let posTotal = 0;
  let negTotal = 0;
  let privPos = 0;
  let privNeg = 0;
  let unprivPos = 0;
  let unprivNeg = 0;

  for (const r of train) {
    const isPriv = isPrivilegedRecord(r, attribute);
    if (isPriv) privTotal++;
    else unprivTotal++;
    if (r.approved === 1) posTotal++;
    else negTotal++;

    if (isPriv && r.approved === 1) privPos++;
    else if (isPriv && r.approved === 0) privNeg++;
    else if (!isPriv && r.approved === 1) unprivPos++;
    else unprivNeg++;
  }

  const wPrivPos = privPos > 0 ? (privTotal * posTotal) / (n * privPos) : 1;
  const wPrivNeg = privNeg > 0 ? (privTotal * negTotal) / (n * privNeg) : 1;
  const wUnprivPos = unprivPos > 0 ? (unprivTotal * posTotal) / (n * unprivPos) : 1;
  const wUnprivNeg = unprivNeg > 0 ? (unprivTotal * negTotal) / (n * unprivNeg) : 1;

  return train.map((r) => {
    const isPriv = isPrivilegedRecord(r, attribute);
    if (isPriv && r.approved === 1) return wPrivPos;
    if (isPriv && r.approved === 0) return wPrivNeg;
    if (!isPriv && r.approved === 1) return wUnprivPos;
    return wUnprivNeg;
  });
}

// Post-Processing Threshold Optimization (Equalized Odds / Disparate Impact Calibration)
export function findOptimalFairThresholds(
  model: TrainedModelInstance,
  validationSet: LoanRecord[],
  attribute: SensitiveAttribute
): { privileged: number; unprivileged: number } {
  let bestScore = -Infinity;
  let bestThresholds = { privileged: 0.5, unprivileged: 0.5 };

  // Precompute probabilities once for fast grid search
  const scored = validationSet.map((r) => ({
    record: r,
    prob: model.predictProba(r),
    isPriv: isPrivilegedRecord(r, attribute),
  }));

  for (let tPriv = 0.42; tPriv <= 0.68; tPriv += 0.02) {
    for (let tUnpriv = 0.24; tUnpriv <= 0.54; tUnpriv += 0.02) {
      let tp = 0,
        fp = 0,
        tn = 0,
        fn = 0;
      let privApp = 0,
        privN = 0,
        unprivApp = 0,
        unprivN = 0;
      let privTp = 0,
        privPos = 0,
        unprivTp = 0,
        unprivPos = 0;

      for (const s of scored) {
        const pred: 0 | 1 = s.prob >= (s.isPriv ? tPriv : tUnpriv) ? 1 : 0;
        const y = s.record.approved;
        if (y === 1 && pred === 1) tp++;
        else if (y === 0 && pred === 1) fp++;
        else if (y === 0 && pred === 0) tn++;
        else fn++;

        if (s.isPriv) {
          privN++;
          if (pred === 1) privApp++;
          if (y === 1) {
            privPos++;
            if (pred === 1) privTp++;
          }
        } else {
          unprivN++;
          if (pred === 1) unprivApp++;
          if (y === 1) {
            unprivPos++;
            if (pred === 1) unprivTp++;
          }
        }
      }

      const acc = (tp + tn) / (scored.length || 1);
      const privRate = privN > 0 ? privApp / privN : 0;
      const unprivRate = unprivN > 0 ? unprivApp / unprivN : 0;
      const di = privRate > 1e-6 ? unprivRate / privRate : 1;
      const diPenalty = Math.abs(1 - Math.min(di, 1 / Math.max(di, 1e-4)));
      const tprPriv = privPos > 0 ? privTp / privPos : 0;
      const tprUnpriv = unprivPos > 0 ? unprivTp / unprivPos : 0;
      const eodPenalty = Math.abs(tprUnpriv - tprPriv);

      // Joint objective: maximize predictive accuracy while enforcing DI ~ 0.92-1.05 and low EOD
      const fairnessBonus = di >= 0.88 && di <= 1.08 ? 0.14 : 0;
      const score = acc - 0.55 * diPenalty - 0.35 * eodPenalty + fairnessBonus;

      if (score > bestScore) {
        bestScore = score;
        bestThresholds = {
          privileged: Number(tPriv.toFixed(2)),
          unprivileged: Number(tUnpriv.toFixed(2)),
        };
      }
    }
  }

  return bestThresholds;
}

export function computeAccuracyFairnessTradeoff(
  model: TrainedModelInstance,
  test: LoanRecord[],
  attribute: SensitiveAttribute
): TradeoffPoint[] {
  const shifts = [0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28];
  return shifts.map((shift) => {
    const evalRes = evaluateModel(
      model,
      test,
      'threshold_optimization',
      {
        privileged: Number(Math.min(0.75, 0.5 + shift * 0.45).toFixed(2)),
        unprivileged: Number(Math.max(0.2, 0.5 - shift * 0.75).toFixed(2)),
      },
      attribute
    );
    const audit = auditFairness(evalRes, attribute);
    return {
      shift: Number(shift.toFixed(2)),
      label: shift === 0 ? 'Baseline (0.50 / 0.50)' : `Δ ${shift.toFixed(2)}`,
      accuracy: Number((evalRes.accuracy * 100).toFixed(1)),
      f1Score: Number((evalRes.f1Score * 100).toFixed(1)),
      disparateImpact: Number(audit.disparateImpact.toFixed(3)),
      statisticalParityDiff: Number(audit.statisticalParityDiff.toFixed(3)),
      equalOpportunityDiff: Number(audit.equalOpportunityDiff.toFixed(3)),
    };
  });
}

export interface FullExperimentBundle {
  modelEvaluations: Record<ModelId, ModelEvaluation>;
  activeBaselineEval: ModelEvaluation;
  activeBaselineModel: TrainedModelInstance;
  activeMitigatedEval: ModelEvaluation;
  activeMitigatedModel: TrainedModelInstance;
  mitigationRows: MitigationComparisonRow[];
  auditsByAttributeBaseline: Record<SensitiveAttribute, FairnessAuditResult>;
  auditsByAttributeMitigated: Record<SensitiveAttribute, FairnessAuditResult>;
  tradeoffCurve: TradeoffPoint[];
}

export function runFullExperimentSuite(
  train: LoanRecord[],
  test: LoanRecord[],
  activeModelId: ModelId,
  activeAttribute: SensitiveAttribute,
  activeMitigation: MitigationStrategy
): FullExperimentBundle {
  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const trainedBaseline: Record<ModelId, TrainedModelInstance> = {} as Record<
    ModelId,
    TrainedModelInstance
  >;
  const modelEvaluations: Record<ModelId, ModelEvaluation> = {} as Record<ModelId, ModelEvaluation>;

  for (const mId of modelIds) {
    const model = trainClassifier(mId, train, { excludeProtected: false });
    trainedBaseline[mId] = model;
    modelEvaluations[mId] = evaluateModel(model, test, 'baseline', { privileged: 0.5, unprivileged: 0.5 }, activeAttribute);
  }

  const baseModel = trainedBaseline[activeModelId];
  const baseEval = modelEvaluations[activeModelId];

  // Strategy 2: Fairness Through Unawareness
  const unawareModel = trainClassifier(activeModelId, train, { excludeProtected: true });
  const unawareEval = evaluateModel(
    unawareModel,
    test,
    'unawareness',
    { privileged: 0.5, unprivileged: 0.5 },
    activeAttribute
  );

  // Strategy 3: Kamiran & Calders Reweighing
  const reweighWeights = computeReweighingWeights(train, activeAttribute);
  const reweighModel = trainClassifier(activeModelId, train, {
    excludeProtected: false,
    sampleWeights: reweighWeights,
  });
  const reweighEval = evaluateModel(
    reweighModel,
    test,
    'reweighing',
    { privileged: 0.5, unprivileged: 0.5 },
    activeAttribute
  );

  // Strategy 4: Post-Processing Threshold Optimization (calibrated on train to prevent test leakage)
  const optThresholds = findOptimalFairThresholds(baseModel, train, activeAttribute);
  const threshEval = evaluateModel(baseModel, test, 'threshold_optimization', optThresholds, activeAttribute);

  const strategyMap: Record<
    MitigationStrategy,
    { label: string; stage: 'None' | 'Pre-Processing' | 'Post-Processing'; eval: ModelEvaluation; model: TrainedModelInstance }
  > = {
    baseline: {
      label: 'Baseline (Unmitigated)',
      stage: 'None',
      eval: baseEval,
      model: baseModel,
    },
    unawareness: {
      label: 'Fairness Through Unawareness',
      stage: 'Pre-Processing',
      eval: unawareEval,
      model: unawareModel,
    },
    reweighing: {
      label: 'Kamiran–Calders Reweighing',
      stage: 'Pre-Processing',
      eval: reweighEval,
      model: reweighModel,
    },
    threshold_optimization: {
      label: 'Group Threshold Optimization',
      stage: 'Post-Processing',
      eval: threshEval,
      model: baseModel,
    },
  };

  const strategies: MitigationStrategy[] = [
    'baseline',
    'unawareness',
    'reweighing',
    'threshold_optimization',
  ];

  const mitigationRows: MitigationComparisonRow[] = strategies.map((strat) => {
    const item = strategyMap[strat];
    const audit = auditFairness(item.eval, activeAttribute);
    return {
      strategy: strat,
      strategyLabel: item.label,
      stage: item.stage,
      accuracy: item.eval.accuracy,
      f1Score: item.eval.f1Score,
      rocAuc: item.eval.rocAuc,
      disparateImpact: audit.disparateImpact,
      statisticalParityDiff: audit.statisticalParityDiff,
      equalOpportunityDiff: audit.equalOpportunityDiff,
      averageOddsDiff: audit.averageOddsDiff,
      status: audit.status,
    };
  });

  const activeChoice = strategyMap[activeMitigation === 'baseline' ? 'threshold_optimization' : activeMitigation];

  const allAttrs: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const auditsByAttributeBaseline = {} as Record<SensitiveAttribute, FairnessAuditResult>;
  const auditsByAttributeMitigated = {} as Record<SensitiveAttribute, FairnessAuditResult>;

  for (const attr of allAttrs) {
    auditsByAttributeBaseline[attr] = auditFairness(baseEval, attr);
    auditsByAttributeMitigated[attr] = auditFairness(activeChoice.eval, attr);
  }

  const tradeoffCurve = computeAccuracyFairnessTradeoff(baseModel, test, activeAttribute);

  return {
    modelEvaluations,
    activeBaselineEval: baseEval,
    activeBaselineModel: baseModel,
    activeMitigatedEval: activeChoice.eval,
    activeMitigatedModel: activeChoice.model,
    mitigationRows,
    auditsByAttributeBaseline,
    auditsByAttributeMitigated,
    tradeoffCurve,
  };
}

export function predictApplicantWithCounterfactuals(
  input: Omit<LoanRecord, 'id' | 'debtToIncome' | 'approved'>,
  baselineModel: TrainedModelInstance,
  mitigatedModel: TrainedModelInstance,
  mitigatedThresholds: { privileged: number; unprivileged: number },
  activeAttribute: SensitiveAttribute
): ApplicantPredictionResult {
  const dtiRatio = computeDebtToIncome(
    input.loanAmount,
    input.loanTermMonths,
    input.applicantIncome,
    input.coapplicantIncome
  );
  const estimatedEmi = computeMonthlyEmi(input.loanAmount, input.loanTermMonths);

  const record: LoanRecord = {
    ...input,
    id: 'LIVE-SIM',
    debtToIncome: dtiRatio,
    approved: 0,
  };

  const baselineProb = baselineModel.predictProba(record);
  const baselineThreshold = 0.5;
  const baselineApproved = baselineProb >= baselineThreshold;

  const isPriv = isPrivilegedRecord(record, activeAttribute);
  const mitigatedThreshold = isPriv ? mitigatedThresholds.privileged : mitigatedThresholds.unprivileged;
  const mitigatedProb = mitigatedModel.predictProba(record);
  const mitigatedApproved = mitigatedProb >= mitigatedThreshold;

  const contributions = baselineModel.explainRecord(record).slice(0, 8);

  // Counterfactual flips across all 4 protected attributes
  const flipSpecs: { attribute: SensitiveAttribute; originalValue: string; flippedRecord: LoanRecord; flippedValue: string }[] = [
    {
      attribute: 'gender',
      originalValue: record.gender,
      flippedValue: record.gender === 'Male' ? 'Female' : 'Male',
      flippedRecord: { ...record, gender: record.gender === 'Male' ? 'Female' : 'Male' },
    },
    {
      attribute: 'propertyArea',
      originalValue: record.propertyArea,
      flippedValue: record.propertyArea === 'Rural' ? 'Urban' : 'Rural',
      flippedRecord: { ...record, propertyArea: record.propertyArea === 'Rural' ? 'Urban' : 'Rural' },
    },
    {
      attribute: 'maritalStatus',
      originalValue: record.maritalStatus,
      flippedValue: record.maritalStatus === 'Married' ? 'Single' : 'Married',
      flippedRecord: {
        ...record,
        maritalStatus: record.maritalStatus === 'Married' ? 'Single' : 'Married',
      },
    },
    {
      attribute: 'ageGroup',
      originalValue: record.ageGroup,
      flippedValue: record.ageGroup === '30-45' ? '18-29' : '30-45',
      flippedRecord: { ...record, ageGroup: record.ageGroup === '30-45' ? '18-29' : '30-45' },
    },
  ];

  const counterfactuals: CounterfactualFlip[] = flipSpecs.map((spec) => {
    const baseFlipProb = baselineModel.predictProba(spec.flippedRecord);
    const baseFlipApproved = baseFlipProb >= baselineThreshold;

    const flipIsPriv = isPrivilegedRecord(spec.flippedRecord, activeAttribute);
    const mitFlipThresh = flipIsPriv ? mitigatedThresholds.privileged : mitigatedThresholds.unprivileged;
    const mitFlipProb = mitigatedModel.predictProba(spec.flippedRecord);
    const mitFlipApproved = mitFlipProb >= mitFlipThresh;

    return {
      attribute: spec.attribute,
      attributeLabel: ATTRIBUTE_META[spec.attribute].label,
      originalValue: spec.originalValue,
      flippedValue: spec.flippedValue,
      baselineOriginalProb: baselineProb,
      baselineFlippedProb: baseFlipProb,
      baselineDecisionChanged: baseFlipApproved !== baselineApproved,
      mitigatedOriginalProb: mitigatedProb,
      mitigatedFlippedProb: mitFlipProb,
      mitigatedDecisionChanged: mitFlipApproved !== mitigatedApproved,
    };
  });

  return {
    baselineProb,
    baselineApproved,
    mitigatedProb,
    mitigatedApproved,
    baselineThreshold,
    mitigatedThreshold,
    contributions,
    counterfactuals,
    dtiRatio,
    estimatedEmi,
  };
}
