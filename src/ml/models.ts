import {
  ConfusionMatrix,
  FeatureContribution,
  FeatureImportance,
  LoanRecord,
  MitigationStrategy,
  ModelEvaluation,
  ModelId,
  RocPoint,
  TrainedModelInstance,
} from './types';
import { isPrivilegedRecord } from './dataset';

export interface FeatureSpec {
  key: string;
  label: string;
  isProtected: boolean;
  extract: (r: LoanRecord) => number;
  formatValue: (r: LoanRecord) => string;
}

export const ALL_FEATURES: FeatureSpec[] = [
  {
    key: 'creditHistory',
    label: 'Credit History',
    isProtected: false,
    extract: (r) => r.creditHistory,
    formatValue: (r) => (r.creditHistory === 1 ? 'Clean (1)' : 'Prior Default (0)'),
  },
  {
    key: 'cibilScore',
    label: 'CIBIL Credit Score',
    isProtected: false,
    extract: (r) => r.cibilScore,
    formatValue: (r) => `${r.cibilScore}`,
  },
  {
    key: 'logTotalIncome',
    label: 'Monthly Total Income',
    isProtected: false,
    extract: (r) => Math.log10(Math.max(10000, r.applicantIncome + r.coapplicantIncome)),
    formatValue: (r) => `₹${(r.applicantIncome + r.coapplicantIncome).toLocaleString('en-IN')}`,
  },
  {
    key: 'debtToIncome',
    label: 'Debt-to-Income Ratio',
    isProtected: false,
    extract: (r) => r.debtToIncome,
    formatValue: (r) => `${(r.debtToIncome * 100).toFixed(1)}%`,
  },
  {
    key: 'loanAmount',
    label: 'Loan Amount (Lakhs)',
    isProtected: false,
    extract: (r) => r.loanAmount,
    formatValue: (r) => `₹${r.loanAmount.toFixed(1)}L`,
  },
  {
    key: 'loanTermMonths',
    label: 'Loan Tenure',
    isProtected: false,
    extract: (r) => r.loanTermMonths,
    formatValue: (r) => `${r.loanTermMonths} mo`,
  },
  {
    key: 'educationGrad',
    label: 'Education Level',
    isProtected: false,
    extract: (r) => (r.education === 'Graduate' ? 1 : 0),
    formatValue: (r) => r.education,
  },
  {
    key: 'employmentSalaried',
    label: 'Employment Type',
    isProtected: false,
    extract: (r) => (r.employmentType === 'Salaried' ? 1 : 0),
    formatValue: (r) => r.employmentType,
  },
  {
    key: 'dependentsNum',
    label: 'Dependents',
    isProtected: false,
    extract: (r) => (r.dependents === '3+' ? 3 : Number(r.dependents)),
    formatValue: (r) => r.dependents,
  },
  {
    key: 'isFemale',
    label: 'Gender (Protected)',
    isProtected: true,
    extract: (r) => (r.gender === 'Female' ? 1 : 0),
    formatValue: (r) => r.gender,
  },
  {
    key: 'isRural',
    label: 'Property Area: Rural (Protected)',
    isProtected: true,
    extract: (r) => (r.propertyArea === 'Rural' ? 1 : 0),
    formatValue: (r) => r.propertyArea,
  },
  {
    key: 'isSingle',
    label: 'Marital Status (Protected)',
    isProtected: true,
    extract: (r) => (r.maritalStatus === 'Single' ? 1 : 0),
    formatValue: (r) => r.maritalStatus,
  },
  {
    key: 'isExtremeAge',
    label: 'Age Cohort: 18-29 / 60+ (Protected)',
    isProtected: true,
    extract: (r) => (r.ageGroup === '18-29' || r.ageGroup === '60+' ? 1 : 0),
    formatValue: (r) => r.ageGroup,
  },
];

export const MODEL_LABELS: Record<ModelId, string> = {
  logistic_regression: 'Logistic Regression',
  decision_tree: 'Decision Tree (CART)',
  random_forest: 'Random Forest Ensemble',
};

function createSeededRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function stratifiedTrainTestSplit(
  records: LoanRecord[],
  testRatio = 0.2
): { train: LoanRecord[]; test: LoanRecord[] } {
  const rng = createSeededRng(42019);
  const positives = records.filter((r) => r.approved === 1);
  const negatives = records.filter((r) => r.approved === 0);

  const shuffle = <T,>(arr: T[]): T[] => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };

  const posShuffled = shuffle(positives);
  const negShuffled = shuffle(negatives);

  const posTestCount = Math.max(1, Math.round(posShuffled.length * testRatio));
  const negTestCount = Math.max(1, Math.round(negShuffled.length * testRatio));

  const test = shuffle([...posShuffled.slice(0, posTestCount), ...negShuffled.slice(0, negTestCount)]);
  const train = shuffle([...posShuffled.slice(posTestCount), ...negShuffled.slice(negTestCount)]);

  return { train, test };
}

interface Scaler {
  means: number[];
  stds: number[];
}

function fitScaler(X: number[][]): Scaler {
  const d = X[0]?.length || 0;
  const n = X.length || 1;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      means[j] += X[i][j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= n;
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = X[i][j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const variance = (stds[j] - 1) / Math.max(1, n);
    stds[j] = variance > 1e-8 ? Math.sqrt(variance) : 1;
  }
  return { means, stds };
}

function transformVector(vec: number[], scaler: Scaler): number[] {
  return vec.map((v, j) => (v - scaler.means[j]) / scaler.stds[j]);
}

function sigmoid(z: number): number {
  const clamped = Math.max(-25, Math.min(25, z));
  return 1 / (1 + Math.exp(-clamped));
}

// ============================================================================
// 1. LOGISTIC REGRESSION (L2-Regularized, Sample-Weighted Batch GD)
// ============================================================================
function trainLogisticRegression(
  train: LoanRecord[],
  features: FeatureSpec[],
  sampleWeights?: number[]
): TrainedModelInstance {
  const rawX = train.map((r) => features.map((f) => f.extract(r)));
  const scaler = fitScaler(rawX);
  const X = rawX.map((row) => transformVector(row, scaler));
  const y = train.map((r) => r.approved);
  const n = X.length;
  const d = features.length;
  const wSample = sampleWeights ?? new Array(n).fill(1);
  const totalWeight = wSample.reduce((s, w) => s + w, 0) || 1;

  const weights = new Array(d).fill(0);
  let bias = 0;
  const lr = 0.35;
  const l2 = 0.018;
  const epochs = 260;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const xi = X[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * xi[j];
      }
      const p = sigmoid(z);
      const err = (p - y[i]) * wSample[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    bias -= (lr * gradB) / totalWeight;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / totalWeight + l2 * weights[j]);
    }
  }

  const absSum = weights.reduce((s, v) => s + Math.abs(v), 0) || 1;
  const featureImportances: FeatureImportance[] = features
    .map((f, j) => ({
      featureKey: f.key,
      label: f.label,
      importance: Math.abs(weights[j]) / absSum,
      signedWeight: weights[j],
      isProtected: f.isProtected,
    }))
    .sort((a, b) => b.importance - a.importance);

  const predictProba = (record: LoanRecord): number => {
    const raw = features.map((f) => f.extract(record));
    const zVec = transformVector(raw, scaler);
    let z = bias;
    for (let j = 0; j < d; j++) {
      z += weights[j] * zVec[j];
    }
    return sigmoid(z);
  };

  const explainRecord = (record: LoanRecord): FeatureContribution[] => {
    const raw = features.map((f) => f.extract(record));
    const zVec = transformVector(raw, scaler);
    return features
      .map((f, j) => ({
        label: f.label,
        valueDisplay: f.formatValue(record),
        contribution: Number((weights[j] * zVec[j]).toFixed(3)),
        isProtected: f.isProtected,
      }))
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  };

  return {
    modelId: 'logistic_regression',
    predictProba,
    explainRecord,
    featureImportances,
  };
}

// ============================================================================
// 2. CART DECISION TREE (Weighted Gini Impurity)
// ============================================================================
interface TreeNode {
  isLeaf: boolean;
  prob: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function weightedGini(indices: number[], y: number[], weights: number[]): { gini: number; prob: number; totalW: number } {
  let wPos = 0;
  let totalW = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    const w = weights[idx];
    totalW += w;
    if (y[idx] === 1) wPos += w;
  }
  if (totalW <= 1e-9) return { gini: 0, prob: 0.5, totalW: 0 };
  const p = wPos / totalW;
  return { gini: 1 - p * p - (1 - p) * (1 - p), prob: p, totalW };
}

function buildCartTree(
  X: number[][],
  y: number[],
  weights: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minLeaf: number,
  featureSubsetCount: number | null,
  rng: () => number,
  importanceAccum: number[]
): TreeNode {
  const { gini: parentGini, prob, totalW } = weightedGini(indices, y, weights);

  if (depth >= maxDepth || indices.length < minLeaf * 2 || parentGini < 1e-5) {
    return { isLeaf: true, prob };
  }

  const d = X[0].length;
  let candidateFeatures: number[] = [];
  if (featureSubsetCount && featureSubsetCount < d) {
    const all = Array.from({ length: d }, (_, idx) => idx);
    for (let i = all.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [all[i], all[j]] = [all[j], all[i]];
    }
    candidateFeatures = all.slice(0, featureSubsetCount);
  } else {
    candidateFeatures = Array.from({ length: d }, (_, idx) => idx);
  }

  let bestGain = 1e-6;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const fIdx of candidateFeatures) {
    const vals = indices.map((i) => X[i][fIdx]).sort((a, b) => a - b);
    const uniqueThresholds: number[] = [];
    const step = Math.max(1, Math.floor(vals.length / 10));
    for (let k = step; k < vals.length; k += step) {
      if (vals[k] !== vals[k - 1]) {
        uniqueThresholds.push((vals[k] + vals[k - 1]) / 2);
      }
    }
    if (uniqueThresholds.length === 0 && vals[0] !== vals[vals.length - 1]) {
      uniqueThresholds.push((vals[0] + vals[vals.length - 1]) / 2);
    }

    for (const thresh of uniqueThresholds) {
      const leftIdx: number[] = [];
      const rightIdx: number[] = [];
      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        if (X[idx][fIdx] <= thresh) leftIdx.push(idx);
        else rightIdx.push(idx);
      }
      if (leftIdx.length < minLeaf || rightIdx.length < minLeaf) continue;

      const leftStats = weightedGini(leftIdx, y, weights);
      const rightStats = weightedGini(rightIdx, y, weights);
      const weightedChildGini =
        (leftStats.totalW / totalW) * leftStats.gini + (rightStats.totalW / totalW) * rightStats.gini;
      const gain = (parentGini - weightedChildGini) * totalW;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
        bestLeft = leftIdx;
        bestRight = rightIdx;
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, prob };
  }

  importanceAccum[bestFeature] += bestGain;

  return {
    isLeaf: false,
    prob,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildCartTree(
      X,
      y,
      weights,
      bestLeft,
      depth + 1,
      maxDepth,
      minLeaf,
      featureSubsetCount,
      rng,
      importanceAccum
    ),
    right: buildCartTree(
      X,
      y,
      weights,
      bestRight,
      depth + 1,
      maxDepth,
      minLeaf,
      featureSubsetCount,
      rng,
      importanceAccum
    ),
  };
}

function predictTreeNode(node: TreeNode, vec: number[]): number {
  let curr = node;
  while (!curr.isLeaf && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    curr = vec[curr.featureIndex] <= curr.threshold ? curr.left! : curr.right!;
  }
  return curr.prob;
}

function buildMarginalExplainer(
  features: FeatureSpec[],
  trainX: number[][],
  predictVec: (vec: number[]) => number
) {
  // Compute baseline median/mean per feature for interventional attribution
  const d = features.length;
  const baselineVec = new Array(d).fill(0);
  for (let j = 0; j < d; j++) {
    const col = trainX.map((row) => row[j]).sort((a, b) => a - b);
    baselineVec[j] = col[Math.floor(col.length / 2)] ?? 0;
  }

  return (record: LoanRecord): FeatureContribution[] => {
    const vec = features.map((f) => f.extract(record));
    const fullProb = predictVec(vec);
    return features
      .map((f, j) => {
        const perturbed = [...vec];
        perturbed[j] = baselineVec[j];
        const perturbedProb = predictVec(perturbed);
        // Scale probability delta to log-odds-like visual magnitude
        const delta = (fullProb - perturbedProb) * 4.0;
        return {
          label: f.label,
          valueDisplay: f.formatValue(record),
          contribution: Number(delta.toFixed(3)),
          isProtected: f.isProtected,
        };
      })
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  };
}

function trainDecisionTree(
  train: LoanRecord[],
  features: FeatureSpec[],
  sampleWeights?: number[]
): TrainedModelInstance {
  const X = train.map((r) => features.map((f) => f.extract(r)));
  const y = train.map((r) => r.approved);
  const weights = sampleWeights ?? new Array(train.length).fill(1);
  const indices = train.map((_, i) => i);
  const rng = createSeededRng(104729);
  const importanceAccum = new Array(features.length).fill(0);

  const root = buildCartTree(X, y, weights, indices, 0, 5, 8, null, rng, importanceAccum);

  const totalImp = importanceAccum.reduce((s, v) => s + v, 0) || 1;
  const featureImportances: FeatureImportance[] = features
    .map((f, j) => ({
      featureKey: f.key,
      label: f.label,
      importance: importanceAccum[j] / totalImp,
      isProtected: f.isProtected,
    }))
    .sort((a, b) => b.importance - a.importance);

  const predictVec = (vec: number[]) => predictTreeNode(root, vec);
  const predictProba = (record: LoanRecord) => predictVec(features.map((f) => f.extract(record)));

  return {
    modelId: 'decision_tree',
    predictProba,
    explainRecord: buildMarginalExplainer(features, X, predictVec),
    featureImportances,
  };
}

// ============================================================================
// 3. RANDOM FOREST ENSEMBLE (Bagged CART Trees with Feature Subsampling)
// ============================================================================
function trainRandomForest(
  train: LoanRecord[],
  features: FeatureSpec[],
  sampleWeights?: number[]
): TrainedModelInstance {
  const X = train.map((r) => features.map((f) => f.extract(r)));
  const y = train.map((r) => r.approved);
  const n = train.length;
  const weights = sampleWeights ?? new Array(n).fill(1);
  const rng = createSeededRng(819113);

  const numTrees = 21;
  const mtry = Math.max(3, Math.ceil(Math.sqrt(features.length)) + 1);
  const trees: TreeNode[] = [];
  const importanceAccum = new Array(features.length).fill(0);

  for (let t = 0; t < numTrees; t++) {
    const bootIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      bootIndices.push(Math.floor(rng() * n));
    }
    const tree = buildCartTree(X, y, weights, bootIndices, 0, 5, 6, mtry, rng, importanceAccum);
    trees.push(tree);
  }

  const totalImp = importanceAccum.reduce((s, v) => s + v, 0) || 1;
  const featureImportances: FeatureImportance[] = features
    .map((f, j) => ({
      featureKey: f.key,
      label: f.label,
      importance: importanceAccum[j] / totalImp,
      isProtected: f.isProtected,
    }))
    .sort((a, b) => b.importance - a.importance);

  const predictVec = (vec: number[]) => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictTreeNode(trees[t], vec);
    }
    return sum / trees.length;
  };

  const predictProba = (record: LoanRecord) => predictVec(features.map((f) => f.extract(record)));

  return {
    modelId: 'random_forest',
    predictProba,
    explainRecord: buildMarginalExplainer(features, X, predictVec),
    featureImportances,
  };
}

export function trainClassifier(
  modelId: ModelId,
  train: LoanRecord[],
  options: { excludeProtected?: boolean; sampleWeights?: number[] } = {}
): TrainedModelInstance {
  const features = options.excludeProtected
    ? ALL_FEATURES.filter((f) => !f.isProtected)
    : ALL_FEATURES;

  switch (modelId) {
    case 'logistic_regression':
      return trainLogisticRegression(train, features, options.sampleWeights);
    case 'decision_tree':
      return trainDecisionTree(train, features, options.sampleWeights);
    case 'random_forest':
      return trainRandomForest(train, features, options.sampleWeights);
  }
}

export function computeConfusion(actual: (0 | 1)[], predicted: (0 | 1)[]): ConfusionMatrix {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < actual.length; i++) {
    if (actual[i] === 1 && predicted[i] === 1) tp++;
    else if (actual[i] === 0 && predicted[i] === 1) fp++;
    else if (actual[i] === 0 && predicted[i] === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn };
}

export function computeRocAndAuc(actual: (0 | 1)[], probs: number[]): { rocCurve: RocPoint[]; rocAuc: number } {
  const pairs = actual.map((y, i) => ({ y, p: probs[i] })).sort((a, b) => b.p - a.p);
  const totalPos = actual.filter((y) => y === 1).length || 1;
  const totalNeg = actual.filter((y) => y === 0).length || 1;

  const fullPoints: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let tp = 0;
  let fp = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    fullPoints.push({
      fpr: fp / totalNeg,
      tpr: tp / totalPos,
      threshold: pairs[i].p,
    });
  }
  fullPoints.push({ fpr: 1, tpr: 1, threshold: 0 });

  // Trapezoidal integration
  let auc = 0;
  for (let i = 1; i < fullPoints.length; i++) {
    const dx = fullPoints[i].fpr - fullPoints[i - 1].fpr;
    const avgY = (fullPoints[i].tpr + fullPoints[i - 1].tpr) / 2;
    auc += dx * avgY;
  }

  // Downsample curve cleanly for SVG chart rendering while preserving endpoints
  const maxPts = 28;
  const step = Math.max(1, Math.floor(fullPoints.length / maxPts));
  const sampled: RocPoint[] = [];
  for (let i = 0; i < fullPoints.length; i += step) {
    sampled.push({
      fpr: Number(fullPoints[i].fpr.toFixed(3)),
      tpr: Number(fullPoints[i].tpr.toFixed(3)),
      threshold: Number(fullPoints[i].threshold.toFixed(3)),
    });
  }
  const last = fullPoints[fullPoints.length - 1];
  if (sampled[sampled.length - 1]?.fpr !== 1 || sampled[sampled.length - 1]?.tpr !== 1) {
    sampled.push({ fpr: 1, tpr: 1, threshold: 0 });
  }

  return { rocCurve: sampled, rocAuc: Math.min(1, Math.max(0, auc)) };
}

export function evaluateModel(
  model: TrainedModelInstance,
  test: LoanRecord[],
  mitigation: MitigationStrategy,
  thresholds: { privileged: number; unprivileged: number } = { privileged: 0.5, unprivileged: 0.5 },
  sensitiveAttrForThreshold: 'gender' | 'propertyArea' | 'maritalStatus' | 'ageGroup' = 'gender'
): ModelEvaluation {
  const actual: (0 | 1)[] = [];
  const probs: number[] = [];
  const preds: (0 | 1)[] = [];

  const testPredictions = test.map((record) => {
    const probability = model.predictProba(record);
    const isPriv = isPrivilegedRecord(record, sensitiveAttrForThreshold);
    const threshold = isPriv ? thresholds.privileged : thresholds.unprivileged;
    const predicted: 0 | 1 = probability >= threshold ? 1 : 0;

    actual.push(record.approved);
    probs.push(probability);
    preds.push(predicted);
    return { record, probability, predicted };
  });

  const cm = computeConfusion(actual, preds);
  const n = test.length || 1;
  const accuracy = (cm.tp + cm.tn) / n;
  const precision = cm.tp + cm.fp > 0 ? cm.tp / (cm.tp + cm.fp) : 0;
  const recall = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;
  const specificity = cm.tn + cm.fp > 0 ? cm.tn / (cm.tn + cm.fp) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const approvalRate = (cm.tp + cm.fp) / n;

  // Binary cross-entropy log loss
  let logLoss = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - 1e-6, Math.max(1e-6, probs[i]));
    logLoss += -(actual[i] * Math.log(p) + (1 - actual[i]) * Math.log(1 - p));
  }
  logLoss /= n;

  const { rocCurve, rocAuc } = computeRocAndAuc(actual, probs);

  return {
    modelId: model.modelId,
    modelName: MODEL_LABELS[model.modelId],
    mitigation,
    accuracy,
    precision,
    recall,
    f1Score,
    specificity,
    rocAuc,
    logLoss,
    approvalRate,
    confusionMatrix: cm,
    rocCurve,
    featureImportances: model.featureImportances,
    thresholds,
    testPredictions,
  };
}
