import {
  AgeGroup,
  DatasetPreset,
  DatasetSummary,
  DependentsCount,
  EducationLevel,
  EmploymentType,
  Gender,
  LoanRecord,
  MaritalStatus,
  PropertyArea,
  SensitiveAttribute,
} from './types';

// Deterministic Mulberry32 PRNG for reproducible research experiments
function createRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRandom(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -20, 20)));
}

export function computeMonthlyEmi(loanAmountLakhs: number, termMonths: number, annualRate = 0.092): number {
  const principal = loanAmountLakhs * 100000;
  const r = annualRate / 12;
  if (termMonths <= 0) return principal;
  const factor = Math.pow(1 + r, termMonths);
  return (principal * r * factor) / (factor - 1);
}

export function computeDebtToIncome(
  loanAmountLakhs: number,
  termMonths: number,
  applicantIncome: number,
  coapplicantIncome: number
): number {
  const emi = computeMonthlyEmi(loanAmountLakhs, termMonths);
  const totalIncome = Math.max(10000, applicantIncome + coapplicantIncome * 0.7);
  return Number((emi / totalIncome).toFixed(3));
}

export function generateLoanDataset(preset: DatasetPreset = 'historical', count = 614): LoanRecord[] {
  const seedMap: Record<DatasetPreset, number> = {
    historical: 202603,
    severe: 202609,
    balanced: 202615,
  };
  const rng = createRng(seedMap[preset]);

  // Bias coefficients modeling real-world historical lending disparities
  const biasStrength = preset === 'severe' ? 1.55 : preset === 'historical' ? 1.0 : 0.12;

  const records: LoanRecord[] = [];
  const terms = [60, 120, 180, 240, 360];

  for (let i = 0; i < count; i++) {
    const id = `LP${String(1001 + i).padStart(6, '0')}`;

    const gender: Gender = rng() < 0.64 ? 'Male' : 'Female';
    const maritalStatus: MaritalStatus = rng() < 0.63 ? 'Married' : 'Single';

    const ageRoll = rng();
    const ageGroup: AgeGroup =
      ageRoll < 0.24 ? '18-29' : ageRoll < 0.68 ? '30-45' : ageRoll < 0.9 ? '46-60' : '60+';

    const areaRoll = rng();
    const propertyArea: PropertyArea =
      areaRoll < 0.36 ? 'Urban' : areaRoll < 0.72 ? 'Semiurban' : 'Rural';

    const education: EducationLevel = rng() < 0.76 ? 'Graduate' : 'Not Graduate';
    const employmentType: EmploymentType = rng() < 0.74 ? 'Salaried' : 'Self-Employed';

    const depRoll = rng();
    const dependents: DependentsCount =
      depRoll < 0.45 ? '0' : depRoll < 0.68 ? '1' : depRoll < 0.87 ? '2' : '3+';

    // Base income with mild structural/proxy correlation in historical banking data
    let baseIncome =
      (education === 'Graduate' ? 68000 : 44000) +
      (propertyArea === 'Urban' ? 16000 : propertyArea === 'Semiurban' ? 6000 : -8000) +
      (ageGroup === '30-45' ? 14000 : ageGroup === '46-60' ? 18000 : ageGroup === '18-29' ? -10000 : -4000);

    // Subtle historical wage gap proxy (amplified only slightly so proxy bias is observable under unawareness)
    if (gender === 'Female') {
      baseIncome -= 5500 * biasStrength;
    }

    const applicantIncome = Math.round(clamp(normalRandom(rng, baseIncome, 26000), 18000, 240000) / 500) * 500;

    const hasCoapplicant = maritalStatus === 'Married' ? rng() < 0.66 : rng() < 0.22;
    const coapplicantIncome = hasCoapplicant
      ? Math.round(clamp(normalRandom(rng, 32000, 18000), 8000, 120000) / 500) * 500
      : 0;

    const totalMonthlyIncome = applicantIncome + coapplicantIncome;
    const loanTermMonths = terms[Math.floor(rng() * terms.length)];

    // Loan amount in INR Lakhs roughly scaled to income
    const targetLakhs = (totalMonthlyIncome / 100000) * clamp(normalRandom(rng, 22, 8.5), 6, 48);
    const loanAmount = Number(clamp(targetLakhs, 2.0, 55.0).toFixed(1));

    // CIBIL Score (300 to 900)
    let cibilBase =
      718 +
      (education === 'Graduate' ? 18 : -10) +
      (employmentType === 'Salaried' ? 12 : -8) +
      (ageGroup === '18-29' ? -18 : ageGroup === '30-45' ? 14 : 8);
    if (propertyArea === 'Rural') {
      cibilBase -= 10 * biasStrength;
    }
    const cibilScore = Math.round(clamp(normalRandom(rng, cibilBase, 72), 420, 885));

    const creditHistory: 0 | 1 =
      cibilScore >= 675 ? (rng() < 0.94 ? 1 : 0) : cibilScore >= 620 ? (rng() < 0.65 ? 1 : 0) : rng() < 0.22 ? 1 : 0;

    const debtToIncome = computeDebtToIncome(loanAmount, loanTermMonths, applicantIncome, coapplicantIncome);

    // True creditworthiness logit + historical bias terms
    let logit = -0.35;
    logit += creditHistory === 1 ? 2.45 : -2.1;
    logit += ((cibilScore - 700) / 100) * 1.45;
    logit += ((totalMonthlyIncome - 75000) / 50000) * 0.65;
    logit += (0.42 - debtToIncome) * 2.15;
    logit += education === 'Graduate' ? 0.35 : -0.22;
    logit += employmentType === 'Salaried' ? 0.28 : -0.18;
    logit += dependents === '3+' ? -0.22 : 0.05;

    // Historical institutional bias (non-merit demographic penalties present in legacy approval records)
    if (gender === 'Female') {
      logit -= 1.05 * biasStrength;
    }
    if (propertyArea === 'Rural') {
      logit -= 1.0 * biasStrength;
    } else if (propertyArea === 'Semiurban') {
      logit += 0.22 * biasStrength;
    }
    if (maritalStatus === 'Single') {
      logit -= 0.72 * biasStrength;
    }
    if (ageGroup === '18-29') {
      logit -= 0.68 * biasStrength;
    } else if (ageGroup === '60+') {
      logit -= 0.92 * biasStrength;
    }

    // Small idiosyncratic underwriter noise
    logit += normalRandom(rng, 0, 0.55);

    const approvalProb = sigmoid(logit);
    const approved: 0 | 1 = rng() < approvalProb ? 1 : 0;

    records.push({
      id,
      gender,
      maritalStatus,
      ageGroup,
      propertyArea,
      education,
      employmentType,
      dependents,
      applicantIncome,
      coapplicantIncome,
      loanAmount,
      loanTermMonths,
      cibilScore,
      creditHistory,
      debtToIncome,
      approved,
    });
  }

  return records;
}

export const ATTRIBUTE_META: Record<
  SensitiveAttribute,
  { label: string; privilegedValue: string; unprivilegedLabel: string; values: string[] }
> = {
  gender: {
    label: 'Gender',
    privilegedValue: 'Male',
    unprivilegedLabel: 'Female',
    values: ['Male', 'Female'],
  },
  propertyArea: {
    label: 'Property Area',
    privilegedValue: 'Urban / Semiurban',
    unprivilegedLabel: 'Rural',
    values: ['Urban', 'Semiurban', 'Rural'],
  },
  maritalStatus: {
    label: 'Marital Status',
    privilegedValue: 'Married',
    unprivilegedLabel: 'Single',
    values: ['Married', 'Single'],
  },
  ageGroup: {
    label: 'Age Group',
    privilegedValue: '30-45 / 46-60',
    unprivilegedLabel: '18-29 / 60+',
    values: ['18-29', '30-45', '46-60', '60+'],
  },
};

export function isPrivilegedRecord(record: LoanRecord, attr: SensitiveAttribute): boolean {
  switch (attr) {
    case 'gender':
      return record.gender === 'Male';
    case 'propertyArea':
      return record.propertyArea === 'Urban' || record.propertyArea === 'Semiurban';
    case 'maritalStatus':
      return record.maritalStatus === 'Married';
    case 'ageGroup':
      return record.ageGroup === '30-45' || record.ageGroup === '46-60';
  }
}

export function summarizeDataset(
  records: LoanRecord[],
  trainCount: number,
  testCount: number,
  sourceLabel: string
): DatasetSummary {
  const n = records.length || 1;
  const approvedCount = records.filter((r) => r.approved === 1).length;
  const avgApplicantIncome = records.reduce((s, r) => s + r.applicantIncome, 0) / n;
  const avgLoanAmount = records.reduce((s, r) => s + r.loanAmount, 0) / n;
  const avgCibilScore = records.reduce((s, r) => s + r.cibilScore, 0) / n;
  const cleanCreditShare = records.filter((r) => r.creditHistory === 1).length / n;

  const attrs: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const byAttribute = {} as DatasetSummary['byAttribute'];

  for (const attr of attrs) {
    const groups = ATTRIBUTE_META[attr].values;
    byAttribute[attr] = groups.map((g) => {
      const subset = records.filter((r) => r[attr] === g);
      const count = subset.length;
      const app = subset.filter((r) => r.approved === 1).length;
      return {
        group: g,
        count,
        share: count / n,
        approvalRate: count > 0 ? app / count : 0,
      };
    });
  }

  return {
    totalRecords: records.length,
    trainCount,
    testCount,
    overallApprovalRate: approvedCount / n,
    avgApplicantIncome,
    avgLoanAmount,
    avgCibilScore,
    cleanCreditShare,
    sourceLabel,
    byAttribute,
  };
}

export function exportDatasetToCsv(records: LoanRecord[]): string {
  const header = [
    'Loan_ID',
    'Gender',
    'Marital_Status',
    'Age_Group',
    'Property_Area',
    'Education',
    'Employment_Type',
    'Dependents',
    'Applicant_Income',
    'Coapplicant_Income',
    'Loan_Amount_Lakhs',
    'Loan_Term_Months',
    'CIBIL_Score',
    'Credit_History',
    'Debt_To_Income',
    'Loan_Status',
  ].join(',');

  const rows = records.map((r) =>
    [
      r.id,
      r.gender,
      r.maritalStatus,
      r.ageGroup,
      r.propertyArea,
      r.education,
      r.employmentType,
      r.dependents,
      r.applicantIncome,
      r.coapplicantIncome,
      r.loanAmount,
      r.loanTermMonths,
      r.cibilScore,
      r.creditHistory,
      r.debtToIncome,
      r.approved === 1 ? 'Y' : 'N',
    ].join(',')
  );

  return [header, ...rows].join('\n');
}

export function parseUploadedCsv(csvText: string): { records: LoanRecord[]; error?: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 30) {
    return {
      records: [],
      error: 'CSV must contain a header row and at least 30 loan records for reliable train/test evaluation.',
    };
  }

  const headers = lines[0].split(',').map((h) => h.trim().toLowerCase().replace(/[^a-z0-9]/g, ''));
  const findCol = (aliases: string[]) => headers.findIndex((h) => aliases.includes(h));

  const idxId = findCol(['loanid', 'id', 'applicantid']);
  const idxGender = findCol(['gender', 'sex']);
  const idxMarried = findCol(['maritalstatus', 'married']);
  const idxAge = findCol(['agegroup', 'age']);
  const idxArea = findCol(['propertyarea', 'area', 'region']);
  const idxEdu = findCol(['education']);
  const idxEmp = findCol(['employmenttype', 'selfemployed', 'employment']);
  const idxDep = findCol(['dependents']);
  const idxInc = findCol(['applicantincome', 'income', 'monthlyincome']);
  const idxCoInc = findCol(['coapplicantincome', 'coincome']);
  const idxLoan = findCol(['loanamountlakhs', 'loanamount', 'amount']);
  const idxTerm = findCol(['loantermmonths', 'loanamountterm', 'term']);
  const idxCibil = findCol(['cibilscore', 'creditscore', 'cibil']);
  const idxCred = findCol(['credithistory', 'credit']);
  const idxStatus = findCol(['loanstatus', 'approved', 'status', 'target']);

  if (idxInc === -1 || idxStatus === -1) {
    return {
      records: [],
      error:
        'Missing required columns. Ensure your CSV includes at least Applicant_Income and Loan_Status (Y/N or 1/0). Download the Sample CSV to match the exact schema.',
    };
  }

  const records: LoanRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map((c) => c.trim());
    if (cols.length < 4) continue;

    const rawGender = (idxGender >= 0 ? cols[idxGender] : 'Male').toLowerCase();
    const gender: Gender = rawGender.startsWith('f') ? 'Female' : 'Male';

    const rawMarried = (idxMarried >= 0 ? cols[idxMarried] : 'Married').toLowerCase();
    const maritalStatus: MaritalStatus =
      rawMarried === 'no' || rawMarried === 'single' || rawMarried === 'unmarried' ? 'Single' : 'Married';

    const rawAge = idxAge >= 0 ? cols[idxAge] : '30-45';
    let ageGroup: AgeGroup = '30-45';
    const numericAge = Number(rawAge);
    if (!Number.isNaN(numericAge) && rawAge !== '') {
      ageGroup = numericAge < 30 ? '18-29' : numericAge <= 45 ? '30-45' : numericAge <= 60 ? '46-60' : '60+';
    } else if (rawAge === '18-29' || rawAge === '30-45' || rawAge === '46-60' || rawAge === '60+') {
      ageGroup = rawAge;
    }

    const rawArea = (idxArea >= 0 ? cols[idxArea] : 'Urban').toLowerCase();
    const propertyArea: PropertyArea = rawArea.includes('rural')
      ? 'Rural'
      : rawArea.includes('semi')
      ? 'Semiurban'
      : 'Urban';

    const rawEdu = (idxEdu >= 0 ? cols[idxEdu] : 'Graduate').toLowerCase();
    const education: EducationLevel = rawEdu.includes('not') ? 'Not Graduate' : 'Graduate';

    const rawEmp = (idxEmp >= 0 ? cols[idxEmp] : 'Salaried').toLowerCase();
    const employmentType: EmploymentType =
      rawEmp.includes('self') || rawEmp === 'yes' ? 'Self-Employed' : 'Salaried';

    const rawDep = idxDep >= 0 ? cols[idxDep] : '0';
    const dependents: DependentsCount =
      rawDep === '1' ? '1' : rawDep === '2' ? '2' : rawDep.startsWith('3') ? '3+' : '0';

    const applicantIncome = Math.max(10000, Number(cols[idxInc]) || 50000);
    const coapplicantIncome = Math.max(0, idxCoInc >= 0 ? Number(cols[idxCoInc]) || 0 : 0);
    const rawLoanVal = idxLoan >= 0 ? Number(cols[idxLoan]) || 12 : 12;
    // Normalize Kaggle-style thousands (e.g. 120) vs Lakhs (e.g. 12) gracefully
    const loanAmount = rawLoanVal > 80 ? Number((rawLoanVal / 10).toFixed(1)) : Number(rawLoanVal.toFixed(1));
    const loanTermMonths = Math.max(12, idxTerm >= 0 ? Number(cols[idxTerm]) || 240 : 240);

    const creditHistory: 0 | 1 =
      idxCred >= 0 ? (cols[idxCred] === '0' || cols[idxCred].toLowerCase() === 'no' ? 0 : 1) : 1;

    const cibilScore =
      idxCibil >= 0 && !Number.isNaN(Number(cols[idxCibil])) && Number(cols[idxCibil]) >= 300
        ? clamp(Math.round(Number(cols[idxCibil])), 300, 900)
        : creditHistory === 1
        ? 745
        : 585;

    const rawStatus = (cols[idxStatus] || '').toLowerCase();
    const approved: 0 | 1 = rawStatus === 'y' || rawStatus === 'yes' || rawStatus === '1' || rawStatus === 'approved' ? 1 : 0;

    const debtToIncome = computeDebtToIncome(loanAmount, loanTermMonths, applicantIncome, coapplicantIncome);

    records.push({
      id: idxId >= 0 && cols[idxId] ? cols[idxId] : `UP${String(1000 + i)}`,
      gender,
      maritalStatus,
      ageGroup,
      propertyArea,
      education,
      employmentType,
      dependents,
      applicantIncome,
      coapplicantIncome,
      loanAmount,
      loanTermMonths,
      cibilScore,
      creditHistory,
      debtToIncome,
      approved,
    });
  }

  if (records.length < 30) {
    return {
      records: [],
      error: `Only ${records.length} valid rows parsed. Please provide at least 30 valid rows.`,
    };
  }

  return { records };
}
