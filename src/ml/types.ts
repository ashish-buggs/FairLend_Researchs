export type Gender = 'Male' | 'Female';
export type MaritalStatus = 'Married' | 'Single';
export type AgeGroup = '18-29' | '30-45' | '46-60' | '60+';
export type PropertyArea = 'Urban' | 'Semiurban' | 'Rural';
export type EducationLevel = 'Graduate' | 'Not Graduate';
export type EmploymentType = 'Salaried' | 'Self-Employed';
export type DependentsCount = '0' | '1' | '2' | '3+';

export type SensitiveAttribute = 'gender' | 'propertyArea' | 'maritalStatus' | 'ageGroup';

export type ModelId = 'logistic_regression' | 'decision_tree' | 'random_forest';

export type MitigationStrategy =
  | 'baseline'
  | 'unawareness'
  | 'reweighing'
  | 'threshold_optimization';

export type DatasetPreset = 'historical' | 'severe' | 'balanced';

export interface LoanRecord {
  id: string;
  gender: Gender;
  maritalStatus: MaritalStatus;
  ageGroup: AgeGroup;
  propertyArea: PropertyArea;
  education: EducationLevel;
  employmentType: EmploymentType;
  dependents: DependentsCount;
  applicantIncome: number; // Monthly INR
  coapplicantIncome: number; // Monthly INR
  loanAmount: number; // INR in Lakhs
  loanTermMonths: number;
  cibilScore: number; // 300 - 900
  creditHistory: 0 | 1; // 1 = Clean, 0 = Prior Default
  debtToIncome: number; // Ratio (0 - 1+)
  approved: 0 | 1; // Ground truth
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface FeatureImportance {
  featureKey: string;
  label: string;
  importance: number; // Normalized 0 - 1
  signedWeight?: number;
  isProtected: boolean;
}

export interface ModelEvaluation {
  modelId: ModelId;
  modelName: string;
  mitigation: MitigationStrategy;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  specificity: number;
  rocAuc: number;
  logLoss: number;
  approvalRate: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  featureImportances: FeatureImportance[];
  thresholds: {
    privileged: number;
    unprivileged: number;
  };
  testPredictions: {
    record: LoanRecord;
    probability: number;
    predicted: 0 | 1;
  }[];
}

export interface SubgroupStats {
  groupValue: string;
  isPrivileged: boolean;
  count: number;
  actualApprovalRate: number;
  predictedApprovalRate: number;
  accuracy: number;
  tpr: number;
  fpr: number;
  ppv: number;
  confusionMatrix: ConfusionMatrix;
}

export type FairnessStatus = 'Fair' | 'Borderline' | 'Biased';

export interface FairnessAuditResult {
  attribute: SensitiveAttribute;
  attributeLabel: string;
  privilegedLabel: string;
  unprivilegedLabel: string;
  privilegedRate: number;
  unprivilegedRate: number;
  statisticalParityDiff: number; // Unpriv - Priv (ideal 0)
  disparateImpact: number; // Unpriv / Priv (ideal >= 0.80)
  equalOpportunityDiff: number; // TPR_unpriv - TPR_priv (ideal 0)
  averageOddsDiff: number; // 0.5 * ((FPR_u - FPR_p) + (TPR_u - TPR_p))
  predictiveParityDiff: number; // PPV_u - PPV_p
  chiSquare: number;
  pValue: number;
  status: FairnessStatus;
  subgroups: SubgroupStats[];
}

export interface TradeoffPoint {
  shift: number;
  label: string;
  accuracy: number;
  f1Score: number;
  disparateImpact: number;
  statisticalParityDiff: number;
  equalOpportunityDiff: number;
}

export interface MitigationComparisonRow {
  strategy: MitigationStrategy;
  strategyLabel: string;
  stage: 'None' | 'Pre-Processing' | 'Post-Processing';
  accuracy: number;
  f1Score: number;
  rocAuc: number;
  disparateImpact: number;
  statisticalParityDiff: number;
  equalOpportunityDiff: number;
  averageOddsDiff: number;
  status: FairnessStatus;
}

export interface FeatureContribution {
  label: string;
  valueDisplay: string;
  contribution: number; // Log-odds or marginal impact
  isProtected: boolean;
}

export interface CounterfactualFlip {
  attribute: SensitiveAttribute;
  attributeLabel: string;
  originalValue: string;
  flippedValue: string;
  baselineOriginalProb: number;
  baselineFlippedProb: number;
  baselineDecisionChanged: boolean;
  mitigatedOriginalProb: number;
  mitigatedFlippedProb: number;
  mitigatedDecisionChanged: boolean;
}

export interface ApplicantPredictionResult {
  baselineProb: number;
  baselineApproved: boolean;
  mitigatedProb: number;
  mitigatedApproved: boolean;
  baselineThreshold: number;
  mitigatedThreshold: number;
  contributions: FeatureContribution[];
  counterfactuals: CounterfactualFlip[];
  dtiRatio: number;
  estimatedEmi: number;
}

export interface DatasetSummary {
  totalRecords: number;
  trainCount: number;
  testCount: number;
  overallApprovalRate: number;
  avgApplicantIncome: number;
  avgLoanAmount: number;
  avgCibilScore: number;
  cleanCreditShare: number;
  sourceLabel: string;
  byAttribute: Record<
    SensitiveAttribute,
    { group: string; count: number; share: number; approvalRate: number }[]
  >;
}

export interface StudentReportMeta {
  studentName: string;
  seatNumber: string;
  collegeName: string;
  guideName: string;
  hodName: string;
  academicYear: string;
  submissionDate: string;
  projectTitle: string;
}

export interface TrainedModelInstance {
  modelId: ModelId;
  predictProba: (record: LoanRecord) => number;
  explainRecord: (record: LoanRecord) => FeatureContribution[];
  featureImportances: FeatureImportance[];
}
