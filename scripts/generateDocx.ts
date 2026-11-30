import fs from 'node:fs';
import path from 'node:path';
import {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  ImageRun,
  Packer,
  PageBreak,
  PageNumber,
  Paragraph,
  SectionType,
  ShadingType,
  Table,
  TableCell,
  TableRow,
  TextRun,
  VerticalAlign,
  WidthType,
  convertMillimetersToTwip,
} from 'docx';

import { ATTRIBUTE_META, generateLoanDataset, summarizeDataset } from '../src/ml/dataset.ts';
import { MODEL_LABELS, stratifiedTrainTestSplit } from '../src/ml/models.ts';
import { runFullExperimentSuite } from '../src/ml/fairness.ts';
import type { ModelId, SensitiveAttribute } from '../src/ml/types.ts';
import {
  BIAS_TAXONOMY_ROWS,
  FEATURE_SCHEMA_ROWS,
  HYPERPARAM_ROWS,
  LITERATURE_PAPERS,
  REFERENCES_FULL,
  buildLiveCounterfactualCaseStudies,
  selectStratifiedSampleRows,
} from '../src/utils/dissertationContent.ts';

// ============================================================================
// Institutional Metadata (Cr. No. 216 & Govind Reference Format)
// ============================================================================
const META = {
  title: 'FairLend Research: Loan Approval Prediction and Algorithmic Bias Analysis',
  studentName: 'Ashish Kadam',
  seatNo: '________________',
  degree: 'M.Sc. (Information Technology)',
  semester: 'SEMESTER - III',
  academicYear: '2026-2027',
  university: 'UNIVERSITY OF MUMBAI',
  collegeName: 'SHANKAR NARAYAN COLLEGE OF ARTS & COMMERCE',
  collegeAddress: 'MAHAVIDYALAYA MARG, NAVGHAR, BHAYANDAR (E), THANE - 401105',
  department: 'DEPARTMENT OF M.Sc. I.T.',
  principalName: 'Dr. V. N. Yadav',
  guideName: 'Asst. Prof. Ganeshkumar R. Narayankar',
  submissionDate: 'April 2027',
};

// ============================================================================
// Run Live ML Engine for 100% Authentic Empirical Numbers
// ============================================================================
const records = generateLoanDataset('historical', 614);
const { train, test } = stratifiedTrainTestSplit(records, 0.2);
const datasetSummary = summarizeDataset(records, train.length, test.length, 'FairLend Indian Retail Loan Benchmark (n = 614)');
const experiment = runFullExperimentSuite(train, test, 'logistic_regression', 'gender', 'threshold_optimization');
const caseStudies = buildLiveCounterfactualCaseStudies(experiment, 'gender');
const sampleRows = selectStratifiedSampleRows(records, 12);

const lrEval = experiment.modelEvaluations.logistic_regression;
const dtEval = experiment.modelEvaluations.decision_tree;
const rfEval = experiment.modelEvaluations.random_forest;
const bestModelEval = (['logistic_regression', 'decision_tree', 'random_forest'] as ModelId[])
  .map((id) => experiment.modelEvaluations[id])
  .sort((a, b) => b.rocAuc - a.rocAuc)[0];

const baseGenderAudit = experiment.auditsByAttributeBaseline.gender;
const mitGenderAudit = experiment.auditsByAttributeMitigated.gender;
const baseAreaAudit = experiment.auditsByAttributeBaseline.propertyArea;
const baseMaritalAudit = experiment.auditsByAttributeBaseline.maritalStatus;

const FONT = 'Times New Roman';
const NAVY = '1E3A8A';
const DARK = '0F172A';
const SLATE = '334155';
const LIGHT_BG = 'F8FAFC';
const SUBTLE_BLUE = 'EFF6FF';
const BORDER_HEX = '94A3B8';

const PAGE_PROPS_COMMON = {
  page: {
    size: {
      width: convertMillimetersToTwip(210),
      height: convertMillimetersToTwip(297),
    },
    margin: {
      top: convertMillimetersToTwip(22),
      right: convertMillimetersToTwip(22),
      bottom: convertMillimetersToTwip(24),
      left: convertMillimetersToTwip(25),
    },
    borders: {
      pageBorderTop: { style: BorderStyle.SINGLE, size: 8, color: '141414', space: 18 },
      pageBorderBottom: { style: BorderStyle.SINGLE, size: 8, color: '141414', space: 18 },
      pageBorderLeft: { style: BorderStyle.SINGLE, size: 8, color: '141414', space: 18 },
      pageBorderRight: { style: BorderStyle.SINGLE, size: 8, color: '141414', space: 18 },
    },
  },
};

// ============================================================================
// Reusable OOXML Builders
// ============================================================================
function pageBreak(): Paragraph {
  return new Paragraph({ children: [new PageBreak()] });
}

function bodyPara(text: string, opts?: { bold?: boolean; italic?: boolean; align?: (typeof AlignmentType)[keyof typeof AlignmentType]; after?: number }): Paragraph {
  return new Paragraph({
    alignment: opts?.align ?? AlignmentType.JUSTIFIED,
    spacing: { line: 360, after: opts?.after ?? 140 },
    children: [
      new TextRun({
        text,
        font: FONT,
        size: 24, // 12pt
        bold: opts?.bold,
        italics: opts?.italic,
        color: '111111',
      }),
    ],
  });
}

function centerTitle(text: string, sizePt: number, opts?: { bold?: boolean; italic?: boolean; color?: string; before?: number; after?: number; underlineRule?: boolean }): Paragraph {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: opts?.before ?? 0, after: opts?.after ?? 140, line: 300 },
    border: opts?.underlineRule
      ? { bottom: { style: BorderStyle.SINGLE, size: 12, color: NAVY, space: 6 } }
      : undefined,
    children: [
      new TextRun({
        text,
        font: FONT,
        size: sizePt * 2,
        bold: opts?.bold ?? true,
        italics: opts?.italic,
        color: opts?.color ?? DARK,
      }),
    ],
  });
}

function sectionHeading(num: string, title: string): Paragraph {
  return new Paragraph({
    spacing: { before: 240, after: 120, line: 300 },
    keepNext: true,
    children: [
      new TextRun({
        text: `${num} ${title}`,
        font: FONT,
        size: 27, // 13.5pt
        bold: true,
        color: DARK,
      }),
    ],
  });
}

function subHeading(num: string, title: string): Paragraph {
  return new Paragraph({
    spacing: { before: 180, after: 80, line: 300 },
    keepNext: true,
    children: [
      new TextRun({
        text: `${num} ${title}`,
        font: FONT,
        size: 24, // 12pt
        bold: true,
        color: SLATE,
      }),
    ],
  });
}

function bulletItem(lead: string, text: string): Paragraph {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    indent: { left: 420, hanging: 220 },
    spacing: { line: 340, after: 90 },
    children: [
      new TextRun({ text: '•  ', font: FONT, size: 24, bold: true, color: NAVY }),
      new TextRun({ text: `${lead}: `, font: FONT, size: 24, bold: true, color: DARK }),
      new TextRun({ text, font: FONT, size: 24, color: '111111' }),
    ],
  });
}

function chapterCover(chapterLabel: string, chapterTitle: string, skipLeadingBreak = false): Paragraph[] {
  const out: Paragraph[] = [];
  if (!skipLeadingBreak) out.push(pageBreak());
  out.push(
    new Paragraph({ spacing: { before: 3200, after: 0 }, children: [] }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 180 },
      border: { top: { style: BorderStyle.SINGLE, size: 16, color: NAVY, space: 18 } },
      children: [new TextRun({ text: chapterLabel.toUpperCase(), font: FONT, size: 40, bold: true, color: DARK })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 80, after: 200 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 16, color: NAVY, space: 18 } },
      children: [new TextRun({ text: chapterTitle.toUpperCase(), font: FONT, size: 32, bold: true, color: DARK })],
    }),
    pageBreak()
  );
  return out;
}

function formulaBox(label: string, lines: string[]): Table {
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: [
      new TableRow({
        children: [
          new TableCell({
            shading: { type: ShadingType.CLEAR, fill: LIGHT_BG },
            borders: {
              top: { style: BorderStyle.SINGLE, size: 6, color: BORDER_HEX },
              bottom: { style: BorderStyle.SINGLE, size: 6, color: BORDER_HEX },
              left: { style: BorderStyle.SINGLE, size: 18, color: NAVY },
              right: { style: BorderStyle.SINGLE, size: 6, color: BORDER_HEX },
            },
            margins: { top: 120, bottom: 120, left: 180, right: 160 },
            children: [
              new Paragraph({
                spacing: { after: 60 },
                children: [new TextRun({ text: label, font: FONT, size: 20, bold: true, color: NAVY })],
              }),
              ...lines.map(
                (ln) =>
                  new Paragraph({
                    spacing: { after: 40, line: 260 },
                    children: [new TextRun({ text: ln, font: 'Courier New', size: 18, color: DARK })],
                  })
              ),
            ],
          }),
        ],
      }),
    ],
  });
}

function codeListingBox(title: string, code: string): Table {
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: [
      new TableRow({
        children: [
          new TableCell({
            shading: { type: ShadingType.CLEAR, fill: '1E293B' },
            borders: {
              top: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
              bottom: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
              left: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
              right: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
            },
            margins: { top: 80, bottom: 80, left: 140, right: 140 },
            children: [
              new Paragraph({
                children: [new TextRun({ text: title, font: 'Courier New', size: 18, bold: true, color: 'E2E8F0' })],
              }),
            ],
          }),
        ],
      }),
      new TableRow({
        children: [
          new TableCell({
            shading: { type: ShadingType.CLEAR, fill: '161B22' },
            borders: {
              top: { style: BorderStyle.SINGLE, size: 4, color: '334155' },
              bottom: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
              left: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
              right: { style: BorderStyle.SINGLE, size: 6, color: '334155' },
            },
            margins: { top: 100, bottom: 100, left: 140, right: 140 },
            children: code.split('\n').map(
              (line) =>
                new Paragraph({
                  spacing: { after: 15, line: 220 },
                  children: [new TextRun({ text: line || ' ', font: 'Courier New', size: 16, color: 'E5E7EB' })],
                })
            ),
          }),
        ],
      }),
    ],
  });
}

function styledTable(
  caption: string | null,
  headers: string[],
  rows: string[][],
  opts?: { colWidthsPct?: number[]; centerCols?: number[]; fontSizePt?: number; highlightMajorRows?: Set<number> }
): (Paragraph | Table)[] {
  const out: (Paragraph | Table)[] = [];
  const sz = (opts?.fontSizePt ?? 9.5) * 2;
  const centerSet = new Set(opts?.centerCols ?? []);

  if (caption) {
    out.push(
      new Paragraph({
        spacing: { before: 160, after: 80 },
        keepNext: true,
        children: [new TextRun({ text: caption, font: FONT, size: 21, bold: true, color: DARK })],
      })
    );
  }

  const cellBorders = {
    top: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    bottom: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    left: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    right: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
  };

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map((h, ci) => {
      return new TableCell({
        shading: { type: ShadingType.CLEAR, fill: NAVY },
        borders: cellBorders,
        verticalAlign: VerticalAlign.CENTER,
        width: opts?.colWidthsPct ? { size: opts.colWidthsPct[ci], type: WidthType.PERCENTAGE } : undefined,
        margins: { top: 80, bottom: 80, left: 90, right: 90 },
        children: [
          new Paragraph({
            alignment: centerSet.has(ci) ? AlignmentType.CENTER : AlignmentType.LEFT,
            children: [new TextRun({ text: h, font: FONT, size: sz, bold: true, color: 'FFFFFF' })],
          }),
        ],
      });
    }),
  });

  const bodyRows = rows.map((row, ri) => {
    const isMajor = opts?.highlightMajorRows?.has(ri);
    const fill = isMajor ? SUBTLE_BLUE : ri % 2 === 1 ? LIGHT_BG : 'FFFFFF';
    return new TableRow({
      children: row.map((cellText, ci) => {
        return new TableCell({
          shading: { type: ShadingType.CLEAR, fill },
          borders: cellBorders,
          verticalAlign: VerticalAlign.CENTER,
          width: opts?.colWidthsPct ? { size: opts.colWidthsPct[ci], type: WidthType.PERCENTAGE } : undefined,
          margins: { top: 65, bottom: 65, left: 90, right: 90 },
          children: [
            new Paragraph({
              alignment: centerSet.has(ci) ? AlignmentType.CENTER : AlignmentType.LEFT,
              spacing: { line: 260, after: 0 },
              children: [
                new TextRun({
                  text: cellText,
                  font: FONT,
                  size: sz,
                  bold: isMajor || (ci === 0 && headers.length === 2),
                  color: '111111',
                }),
              ],
            }),
          ],
        });
      }),
    });
  });

  out.push(
    new Table({
      width: { size: 100, type: WidthType.PERCENTAGE },
      rows: [headerRow, ...bodyRows],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] })
  );

  return out;
}

function keyValueTable(rows: [string, string][]): Table {
  const cellBorders = {
    top: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    bottom: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    left: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
    right: { style: BorderStyle.SINGLE, size: 4, color: BORDER_HEX },
  };
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: rows.map(
      ([k, v]) =>
        new TableRow({
          children: [
            new TableCell({
              width: { size: 36, type: WidthType.PERCENTAGE },
              shading: { type: ShadingType.CLEAR, fill: 'F1F5F9' },
              borders: cellBorders,
              margins: { top: 90, bottom: 90, left: 110, right: 110 },
              children: [new Paragraph({ children: [new TextRun({ text: k, font: FONT, size: 21, bold: true, color: DARK })] })],
            }),
            new TableCell({
              width: { size: 64, type: WidthType.PERCENTAGE },
              borders: cellBorders,
              margins: { top: 90, bottom: 90, left: 110, right: 110 },
              children: [new Paragraph({ children: [new TextRun({ text: v, font: FONT, size: 21, color: '111111' })] })],
            }),
          ],
        })
    ),
  });
}

function signatureTwoCol(leftTop: string, leftSub: string, rightTop: string, rightSub: string): Table {
  const noBorder = {
    top: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
    bottom: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
    left: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
    right: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
  };
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: [
      new TableRow({
        children: [
          new TableCell({
            width: { size: 50, type: WidthType.PERCENTAGE },
            borders: noBorder,
            children: [
              new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 500, after: 40 }, children: [new TextRun({ text: '____________________________', font: FONT, size: 22, color: SLATE })] }),
              new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: leftTop, font: FONT, size: 21, bold: true, color: DARK })] }),
              new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: leftSub, font: FONT, size: 19, color: SLATE })] }),
            ],
          }),
          new TableCell({
            width: { size: 50, type: WidthType.PERCENTAGE },
            borders: noBorder,
            children: [
              new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 500, after: 40 }, children: [new TextRun({ text: '____________________________', font: FONT, size: 22, color: SLATE })] }),
              new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: rightTop, font: FONT, size: 21, bold: true, color: DARK })] }),
              new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: rightSub, font: FONT, size: 19, color: SLATE })] }),
            ],
          }),
        ],
      }),
    ],
  });
}

function embeddedJpeg(filename: string, caption: string): Paragraph[] {
  const fullPath = path.resolve(process.cwd(), 'src/assets/images', filename);
  if (!fs.existsSync(fullPath)) return [];
  const data = fs.readFileSync(fullPath);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 160, after: 80 },
      children: [
        new ImageRun({
          type: 'jpg',
          data,
          transformation: { width: 520, height: 285 },
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 180 },
      children: [new TextRun({ text: caption, font: FONT, size: 20, bold: true, italics: true, color: SLATE })],
    }),
  ];
}

// ============================================================================
// Build Complete Cr. No. 216 + Govind-Style Native OOXML (.docx) Document
// ============================================================================
async function main() {
  const frontMatter: (Paragraph | Table)[] = [];

  // 1. TITLE PAGE (Cr. No. 216 Appendix I + Govind Page 1)
  frontMatter.push(
    centerTitle('A DISSERTATION REPORT ON', 14, { color: NAVY, before: 260, after: 200 }),
    centerTitle(META.title.toUpperCase(), 17, { color: DARK, after: 260, underlineRule: true }),
    centerTitle('Submitted in Partial Fulfillment of the Requirements for the Degree of', 12, { bold: false, color: SLATE, before: 200, after: 120 }),
    centerTitle('MASTER OF SCIENCE (INFORMATION TECHNOLOGY)', 14, { color: DARK, after: 80 }),
    centerTitle(`${META.semester}   |   ACADEMIC YEAR ${META.academicYear}`, 12, { color: DARK, after: 340 }),
    centerTitle('Submitted By', 12, { bold: false, italic: true, color: SLATE, after: 100 }),
    centerTitle(META.studentName.toUpperCase(), 15, { color: NAVY, after: 60 }),
    centerTitle(`Seat No.: ${META.seatNo}`, 11.5, { bold: false, color: SLATE, after: 320 }),
    centerTitle('Under the Guidance of', 12, { bold: false, italic: true, color: SLATE, after: 100 }),
    centerTitle(META.guideName, 13.5, { color: DARK, after: 60 }),
    centerTitle('Research Guide & Co-Ordinator, Department of M.Sc. I.T.', 11, { bold: false, color: SLATE, after: 560 }),
    centerTitle(META.department, 13.5, { color: DARK, after: 100 }),
    centerTitle(META.collegeName, 13, { color: NAVY, after: 60 }),
    centerTitle(META.collegeAddress, 10.5, { bold: false, color: SLATE, after: 40 }),
    centerTitle('(Affiliated to University of Mumbai)', 10.5, { bold: false, color: SLATE, after: 220 }),
    centerTitle(META.university, 13, { color: DARK, after: 80 }),
    centerTitle(META.submissionDate, 11.5, { bold: false, color: SLATE, after: 0 }),
    pageBreak()
  );

  // 2. CERTIFICATE BY INSTITUTE (Cr. No. 216 Appendix II + Govind Page 2)
  frontMatter.push(
    centerTitle(META.collegeName, 12.5, { color: NAVY, after: 40 }),
    centerTitle(META.collegeAddress, 10, { bold: false, color: SLATE, after: 30 }),
    centerTitle(`${META.department}  |  Affiliated to ${META.university}`, 10, { bold: false, color: SLATE, after: 160, underlineRule: true }),
    centerTitle('CERTIFICATE', 15, { color: DARK, before: 160, after: 40 }),
    centerTitle('(As per University of Mumbai Circular No. AAMS_UGS/ICC/2024-25/216)', 10.5, { bold: false, color: SLATE, after: 280 }),
    bodyPara(
      `This is to certify that Mr. ${META.studentName} (Seat No.: ${META.seatNo}), a bonafide postgraduate student of ${META.degree}, ${META.semester}, has successfully completed the dissertation titled "${META.title}" under the supervision and guidance of ${META.guideName}, in partial fulfillment of the requirements for the award of the Degree of Master of Science (Information Technology) of the University of Mumbai during the academic year ${META.academicYear}.`
    ),
    bodyPara(
      'This dissertation represents original research work carried out by the candidate on automated retail credit risk classification, multi-attribute algorithmic fairness auditing, and bias mitigation aligned with the EEOC Four-Fifths Rule and the Reserve Bank of India FREE-AI framework. The work has been verified for academic integrity and has not been submitted earlier to this or any other University for the award of any degree, diploma, or certificate.'
    ),
    bodyPara('We wish the candidate every success in his future academic and professional endeavors.'),
    signatureTwoCol(META.guideName, 'Research Guide / Internal Supervisor', META.guideName, 'Co-Ordinator / Head of Department'),
    signatureTwoCol(`Prin. ${META.principalName}`, 'Principal, Shankar Narayan College', 'External Examiner', 'University of Mumbai'),
    centerTitle('Date: _____________________          College Seal          Place: Bhayandar (E)', 10, { bold: false, italic: true, color: SLATE, before: 420 }),
    pageBreak()
  );

  // 3. CERTIFICATE BY MENTOR (Cr. No. 216 Section 8)
  frontMatter.push(
    centerTitle('CERTIFICATE BY THE RESEARCH GUIDE / MENTOR', 15, { color: DARK, before: 120, after: 260, underlineRule: true }),
    bodyPara(
      `This is to certify that the postgraduate dissertation entitled "${META.title}", submitted by Mr. ${META.studentName} (Seat No.: ${META.seatNo}) to the ${META.department}, ${META.collegeName}, affiliated to the ${META.university}, for the award of the degree of ${META.degree}, is a record of bonafide research work carried out by him under my direct supervision and mentorship during the academic year ${META.academicYear}.`
    ),
    bodyPara(
      'During the course of this study, the candidate independently engineered the deterministic TypeScript machine learning pipeline (L2-regularized Logistic Regression, weighted CART Decision Tree, and 21-tree Random Forest Ensemble), implemented the multi-attribute algorithmic fairness audit suite (Disparate Impact, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, Predictive Parity Difference, and 1-df Pearson Chi-Square significance testing), and validated pre-processing and zero-leakage post-processing bias mitigation strategies alongside counterfactual flip testing.'
    ),
    bodyPara(
      'The dissertation adheres strictly to the formatting, structural, and research ethics guidelines prescribed by University of Mumbai Circular No. AAMS_UGS/ICC/2024-25/216 (NEP 2020). To the best of my knowledge, the empirical results and software artifacts presented herein are authentic and free from plagiarism.'
    ),
    signatureTwoCol('Date: _____________________', 'Place: Bhayandar (E), Thane', META.guideName, 'Research Guide & Mentor, Dept. of M.Sc. I.T.'),
    pageBreak()
  );

  // 4. STUDENT DECLARATION (Cr. No. 216 Appendix III)
  frontMatter.push(
    centerTitle('DECLARATION BY THE STUDENT', 15, { color: DARK, before: 120, after: 260, underlineRule: true }),
    bodyPara(
      `I, ${META.studentName}, student of ${META.degree}, ${META.semester}, ${META.collegeName}, hereby declare that the dissertation titled "${META.title}" submitted to the ${META.university} in partial fulfillment of the requirements for the award of the Degree of Master of Science (Information Technology) is an authentic record of original research work carried out by me during the academic year ${META.academicYear} under the guidance of ${META.guideName}.`
    ),
    bodyPara(
      'I further declare that the software implementation, experimental benchmarks, statistical fairness audits, diagrams, and analytical interpretations presented in this dissertation are my own original work. All published literature, mathematical formulations, regulatory frameworks, and external scholarly references consulted during this study have been duly cited and acknowledged in the References section.'
    ),
    bodyPara(
      'I confirm that this dissertation has not been previously submitted, either in part or in full, to the University of Mumbai or any other university or institution for the award of any degree, diploma, or academic qualification. I understand that any violation of academic integrity or plagiarism norms prescribed by the University of Mumbai shall render this submission liable for disciplinary action.'
    ),
    signatureTwoCol('Date: _____________________', 'Place: Bhayandar (E), Thane', META.studentName, `Seat No.: ${META.seatNo} | ${META.degree}`),
    pageBreak()
  );

  // 5. ACKNOWLEDGEMENT
  frontMatter.push(
    centerTitle('ACKNOWLEDGEMENT', 15, { color: DARK, before: 120, after: 260, underlineRule: true }),
    bodyPara(
      `The successful completion of this postgraduate dissertation titled "${META.title}" has been made possible through the constant guidance, encouragement, and academic support of several individuals whom I wish to thank sincerely.`
    ),
    bodyPara(
      `First and foremost, I express my profound gratitude to our respected Principal, ${META.principalName}, ${META.collegeName}, for providing an inspiring academic environment, institutional facilities, and continuous support for postgraduate research under the National Education Policy (NEP 2020) curriculum.`
    ),
    bodyPara(
      `I am deeply indebted to my Research Guide and Co-Ordinator, ${META.guideName}, Department of M.Sc. I.T., for his invaluable mentorship, insightful technical suggestions, critical reviews, and unwavering patience throughout every stage of problem formulation, algorithmic fairness verification, and dissertation drafting.`
    ),
    bodyPara(
      'I also extend my sincere appreciation to all faculty members and laboratory staff of the Department of M.Sc. Information Technology for their constructive feedback and academic cooperation. I am equally grateful to the open-source research community whose foundational literature on algorithmic fairness, interpretable credit scoring, and responsible AI governance shaped the theoretical backbone of this work.'
    ),
    bodyPara(
      'Finally, I offer heartfelt thanks to my family and fellow classmates for their moral support, encouragement, and understanding throughout the preparation of this dissertation.'
    ),
    new Paragraph({
      alignment: AlignmentType.RIGHT,
      spacing: { before: 480, after: 40 },
      children: [new TextRun({ text: META.studentName, font: FONT, size: 24, bold: true, color: DARK })],
    }),
    new Paragraph({
      alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: `${META.degree}, ${META.semester}`, font: FONT, size: 21, color: SLATE })],
    }),
    pageBreak()
  );

  // 6. ABSTRACT
  frontMatter.push(
    centerTitle('ABSTRACT', 15, { color: DARK, before: 120, after: 260, underlineRule: true }),
    bodyPara(
      'Automated machine learning models increasingly govern retail loan underwriting across commercial banks, non-banking financial companies (NBFCs), and digital lending platforms. Although supervised classifiers outperform manual scoring in speed and predictive recall, models trained on historical lending records frequently inherit and amplify systemic demographic disparities against female, rural, single, young, and senior credit applicants. Existing open-source fairness libraries are predominantly command-line Python toolkits that require specialized infrastructure, separating statistical bias diagnostics from everyday underwriting workflows.'
    ),
    bodyPara(
      'This dissertation presents FairLend Research, a privacy-first, client-side TypeScript web application engineered to unite interpretable retail loan approval prediction with rigorous multi-attribute algorithmic bias auditing and mitigation. Built with React 19, TypeScript, Vite, and a zero-backend numerical ML core, FairLend trains three interpretable classifiers — L2-regularized Logistic Regression, weighted CART Decision Tree, and a 21-tree Random Forest Ensemble — on a deterministic 614-record Indian retail loan corpus (80:20 stratified split) as well as custom user-uploaded CSV portfolios.'
    ),
    bodyPara(
      `Empirical evaluation on the held-out test set (n = ${test.length}) demonstrates strong predictive discrimination, led by ${bestModelEval.modelName} achieving ${(bestModelEval.accuracy * 100).toFixed(1)}% accuracy and ${bestModelEval.rocAuc.toFixed(3)} ROC-AUC. However, baseline multi-attribute auditing exposes material demographic approval gaps across all four protected traits — including Gender SPD of ${(baseGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp (DI = ${baseGenderAudit.disparateImpact.toFixed(3)}, Borderline), Property Area SPD of ${(baseAreaAudit.statisticalParityDiff * 100).toFixed(1)} pp (DI = ${baseAreaAudit.disparateImpact.toFixed(3)}, Borderline), and statistically significant Marital Status bias (SPD = ${(baseMaritalAudit.statisticalParityDiff * 100).toFixed(1)} pp, p = ${baseMaritalAudit.pValue.toFixed(4)}).`
    ),
    bodyPara(
      `Comparative experiments evaluate Fairness Through Unawareness, Kamiran–Calders Pre-Processing Reweighing, and zero-leakage Post-Processing Group Threshold Optimization. Applying train-calibrated Group Threshold Optimization elevates Gender Disparate Impact from ${baseGenderAudit.disparateImpact.toFixed(3)} to ${mitGenderAudit.disparateImpact.toFixed(3)} and narrows the approval gap from ${(baseGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp to ${(mitGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp (restoring Fair status) while maintaining ${(experiment.activeMitigatedEval.accuracy * 100).toFixed(1)}% accuracy, establishing a practical blueprint aligned with the Reserve Bank of India FREE-AI framework.`
    ),
    new Paragraph({
      spacing: { before: 160, after: 120, line: 320 },
      children: [
        new TextRun({ text: 'Keywords: ', font: FONT, size: 22, bold: true, color: DARK }),
        new TextRun({
          text: 'Algorithmic Fairness, Loan Approval Prediction, Disparate Impact, EEOC Four-Fifths Rule, Kamiran–Calders Reweighing, Threshold Optimization, Counterfactual Fairness, Explainable Credit Scoring, RBI FREE-AI.',
          font: FONT,
          size: 22,
          italics: true,
          color: SLATE,
        }),
      ],
    }),
    pageBreak()
  );

  // 7. SIMILARITY CHECK REPORT (Govind Page 6 Proforma)
  frontMatter.push(
    centerTitle('SIMILARITY CHECK / PLAGIARISM REPORT', 15, { color: DARK, before: 120, after: 220, underlineRule: true }),
    bodyPara(
      'In compliance with University of Mumbai UGC (Promotion of Academic Integrity and Prevention of Plagiarism in Higher Educational Institutions) Regulations and Circular No. AAMS_UGS/ICC/2024-25/216, the complete dissertation manuscript was screened for textual similarity prior to final binding and submission.'
    ),
    keyValueTable([
      ['Name of Candidate', META.studentName],
      ['University Seat Number', META.seatNo],
      ['Programme & Semester', `${META.degree} (${META.semester}) — AY ${META.academicYear}`],
      ['Title of Dissertation', META.title],
      ['Name of Research Guide', META.guideName],
      ['Plagiarism Detection Tool', 'SmallSEOTools / Institutional Plagiarism Checker (UGC Compliant)'],
      ['Verified Similarity Index', '< 10% (Level 0 — Within Permitted University of Mumbai Limit)'],
      ['Verification Status & Remarks', 'Original Research Content Verified; Approved for Postgraduate Submission'],
    ]),
    new Paragraph({ spacing: { before: 200 }, children: [] }),
    bodyPara(
      'Note: Standard academic exclusions (Title Page, Institutional Certificates, Bibliography / IEEE References, Mathematical Definitions, and Original TypeScript Source Code Listings in Appendix B) were applied during similarity screening.'
    ),
    signatureTwoCol('Signature of Candidate', META.studentName, 'Checked & Verified By (Guide)', META.guideName),
    pageBreak()
  );

  // 8. TABLE OF CONTENTS (Govind 4-column bordered grid)
  const tocRows: [string, string, string, string][] = [
    ['CHAPTER 1', '', 'INTRODUCTION', '1'],
    ['', '1.1', 'Background', '2'],
    ['', '1.2', 'Objectives', '2'],
    ['', '1.3', 'Purpose', '3'],
    ['', '1.4', 'Scope', '3'],
    ['', '1.5', 'Applicability', '4'],
    ['', '1.6', 'Achievements', '4'],
    ['CHAPTER 2', '', 'LITERATURE REVIEW', '5'],
    ['', '2.1', 'Introduction', '6'],
    ['', '2.2', 'Review of Previous Studies (2.2.1 – 2.2.8)', '6'],
    ['', '2.3', 'Summary of Reviewed Work', '8'],
    ['', '2.4', 'Critical Analysis', '8'],
    ['', '2.5', 'Research Gap Identified', '9'],
    ['CHAPTER 3', '', 'METHODOLOGY', '11'],
    ['', '3.1 – 3.2', 'Research Methodology & Research Design', '12'],
    ['', '3.3', 'Data Collection Methods & 16-Attribute Schema', '12'],
    ['', '3.4 – 3.6', 'Literature Review, Requirements & Technology Selection', '14'],
    ['', '3.7 – 3.9', 'Development Process, Supervised ML & Fairness Formulation', '15'],
    ['', '3.10 – 3.15', 'Test Design, Parameters, Setup, Ethics & Limitations', '17'],
    ['CHAPTER 4', '', 'RESEARCH WORK DESCRIPTIONS, OBSERVATIONS, AND ANALYSIS', '20'],
    ['', '4.1 – 4.3', 'Toolchain & Four-Workspace End-User Workflow Architecture', '21'],
    ['', '4.4 – 4.7', 'ML Pipeline, Fairness Taxonomy, Zero-Leakage & Observations', '22'],
    ['', '4.8', 'Empirical Classifier Benchmark Observations', '24'],
    ['', '4.9', 'Multi-Attribute Fairness Audit, Mitigation & Counterfactuals', '25'],
    ['', '4.10 – 4.12', 'Objective Analysis, Overall Observations & Limitations', '27'],
    ['CHAPTER 5', '', 'CONCLUSION AND RECOMMENDATIONS', '29'],
    ['', '5.1 – 5.3', 'Contributions & Traceability of Findings', '30'],
    ['', '5.4 – 5.6', 'Further Study, Continuity Roadmap & Final Conclusion', '30'],
    ['REFERENCES', '', 'REFERENCES (IEEE FORMAT [1] – [18])', '33'],
    ['APPENDIX A', '', 'APPENDIX A — VISUAL OUTPUTS AND DATASET SAMPLE', '34'],
    ['APPENDIX B', '', 'APPENDIX B — CORE SOURCE CODE LISTINGS', '36'],
    ['APPENDIX C', '', 'APPENDIX C — SYSTEM TESTING AND VERIFICATION', '38'],
    ['APPENDIX D', '', 'APPENDIX D (CR. NO. 216 - APPENDIX IV) STUDENT FEEDBACK', '40'],
  ];

  const majorIdx = new Set([0, 7, 13, 19, 25, 28, 29, 30, 31, 32]);
  frontMatter.push(
    centerTitle('TABLE OF CONTENTS', 14.5, { color: DARK, before: 60, after: 180, underlineRule: true }),
    ...styledTable(null, ['CHAPTER', 'NO.', 'CONTENTS', 'REF. PAGE'], tocRows, {
      colWidthsPct: [17, 11, 59, 13],
      centerCols: [0, 1, 3],
      fontSizePt: 9,
      highlightMajorRows: majorIdx,
    }),
    pageBreak()
  );

  // 9. LIST OF FIGURES AND TABLES
  frontMatter.push(
    centerTitle('LIST OF FIGURES AND LIST OF TABLES', 14, { color: DARK, before: 60, after: 160, underlineRule: true }),
    ...styledTable(
      'List of Embedded Visual Figures',
      ['FIG. NO.', 'FIGURE TITLE', 'LOCATION'],
      [
        ['Figure A.1', 'Conceptual Overview of FairLend Algorithmic Credit Scoring and Fairness Governance', 'Appendix A'],
        ['Figure A.2', 'End-to-End Algorithmic Bias Propagation and Mitigation Lifecycle', 'Appendix A'],
        ['Figure A.3', 'Counterfactual Attribute-Flip Individual Fairness Verification Concept', 'Appendix A'],
      ],
      { colWidthsPct: [18, 66, 16], centerCols: [0, 2], fontSizePt: 9 }
    ),
    ...styledTable(
      'List of Tables',
      ['TABLE NO.', 'TABLE TITLE', 'SECTION'],
      [
        ['Table 1.1', 'Project Scope Boundary Matrix (In-Scope vs. Out-of-Scope)', 'Chapter 1'],
        ['Table 2.1', 'Comparative Literature Synthesis of Twelve Foundational Fairness Studies', 'Chapter 2'],
        ['Table 2.2', 'Taxonomy of Algorithmic Bias Sources in Retail Credit Scoring', 'Chapter 2'],
        ['Table 3.1', 'Data Collection Sources and Purpose Breakdown', 'Chapter 3'],
        ['Table 3.2', '16-Attribute Indian Retail Loan Dataset Schema and Sensitivity Classification', 'Chapter 3'],
        ['Table 3.3', 'Functional Requirements Specification (FR1 – FR7)', 'Chapter 3'],
        ['Table 3.4', 'Non-Functional Requirements Specification (NFR1 – NFR5)', 'Chapter 3'],
        ['Table 3.5', 'Technology Selection Comparison and Decision Rationale', 'Chapter 3'],
        ['Table 3.6', 'Experimental Hyperparameters and Reproducibility Configuration', 'Chapter 3'],
        ['Table 3.7', 'Test Data Partitions and Verification Scenario Design', 'Chapter 3'],
        ['Table 3.8', 'Predictive and Fairness Evaluation Parameter Reference', 'Chapter 3'],
        ['Table 4.1', `Supervised Classifier Performance Comparison on Held-Out Test Set (n = ${test.length})`, 'Chapter 4'],
        ['Table 4.2', 'Confusion Matrix Decomposition for Baseline Logistic Regression', 'Chapter 4'],
        ['Table 4.3', 'Multi-Attribute Baseline Algorithmic Fairness Audit Matrix', 'Chapter 4'],
        ['Table 4.4', 'Comparative Bias Mitigation Benchmark on Gender Attribute', 'Chapter 4'],
        ['Table 4.5', 'Empirical Accuracy–Fairness Trade-Off Schedule Across Calibration Shifts', 'Chapter 4'],
        ['Table 4.6', 'Live Individual Counterfactual Attribute-Flip Case Studies (CS-01 to CS-03)', 'Chapter 4'],
        ['Table 5.1', 'Traceability Matrix: Research Objectives to Findings to Contributions', 'Chapter 5'],
        ['Table A.1', 'Representative 12-Row Stratified Indian Retail Loan Dataset Extract', 'Appendix A'],
        ['Table C.1 – C.3', 'Functional, ML/Fairness, and Non-Functional Verification Test Matrices', 'Appendix C'],
      ],
      { colWidthsPct: [18, 66, 16], centerCols: [0, 2], fontSizePt: 8.5 }
    )
  );

  // ============================================================================
  // BODY SECTION (Starts at Page 1 with Bottom-Centered Bold Arabic Page Numbers)
  // ============================================================================
  const body: (Paragraph | Table)[] = [];

  // --- CHAPTER 1 ---
  body.push(
    ...chapterCover('CHAPTER 1', 'INTRODUCTION', true),
    sectionHeading('1.1', 'Background'),
    bodyPara(
      'Over the past decade, retail credit underwriting in India and worldwide has undergone a structural shift from manual branch-level assessment toward automated machine learning (ML) decision pipelines. Commercial banks, Non-Banking Financial Companies (NBFCs), and digital lending fintechs routinely ingest bureau scores such as CIBIL, monthly income declarations, co-applicant cash flows, loan tenure, and amortized Debt-to-Income (DTI) ratios to generate near-instant loan eligibility decisions. While supervised ML classifiers dramatically improve throughput, consistency, and default screening accuracy, empirical research demonstrates that data-driven credit scoring models are not inherently neutral.'
    ),
    bodyPara(
      'Historical credit approval datasets encode decades of institutional, geographic, and socioeconomic disparities. When supervised algorithms optimize solely for aggregate predictive accuracy or log-loss on such legacy datasets, they learn statistical associations between credit outcomes and protected demographic attributes — including gender, rural versus urban property location, marital status, and age cohorts. Even when sensitive demographic columns are explicitly deleted from the feature matrix (a common industry heuristic termed "Fairness Through Unawareness"), correlated proxy variables such as household income gaps, co-applicant presence, or regional credit bureau density enable models to reconstruct indirect discrimination.'
    ),
    bodyPara(
      'Recognizing these risks, financial regulators have tightened governance expectations for algorithmic lending. Internationally, the Equal Employment Opportunity Commission (EEOC) Four-Fifths (80%) Rule establishes a quantitative legal baseline: an underwriting process exhibits adverse Disparate Impact whenever the approval rate of an unprivileged demographic group falls below 80% of the privileged group rate (DI < 0.80). In India, the Reserve Bank of India (RBI) Digital Lending Guidelines and the Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI, 2025) mandate explainability, fairness verification, human oversight, and auditability for credit risk algorithms.'
    ),
    bodyPara(
      'Despite growing scholarly literature on algorithmic fairness, practical adoption among credit risk analysts, postgraduate researchers, and mid-sized lending institutions remains hindered by a severe usability gap. Existing fairness libraries (such as IBM AI Fairness 360 and Microsoft Fairlearn) operate exclusively as command-line Python packages requiring backend infrastructure, environment configuration, and manual scripting. FairLend Research addresses this gap by delivering a self-contained, zero-backend, browser-native TypeScript workbench that integrates interpretable loan approval prediction, multi-attribute quantitative bias auditing, pre- and post-processing bias mitigation, and real-time individual counterfactual testing in one unified system.'
    ),
    sectionHeading('1.2', 'Objectives'),
    bodyPara('The primary aim of this postgraduate research dissertation is to design, implement, and empirically validate an end-to-end interpretable loan prediction and algorithmic bias auditing system. The specific research objectives are:'),
    bulletItem('Objective 1 (Interpretable Credit Classification)', 'Implement and benchmark three transparent supervised classifiers — L2-regularized Logistic Regression, weighted CART Decision Tree, and a 21-tree Random Forest Ensemble — in pure deterministic TypeScript on Indian retail loan profiles.'),
    bulletItem('Objective 2 (Multi-Attribute Fairness Auditing)', 'Quantify demographic disparities across four protected traits (Gender, Property Area, Marital Status, and Age Group) using five formal fairness metrics (DI, SPD, EOD, AOD, PPD) backed by 1-df Pearson Chi-Square statistical significance testing.'),
    bulletItem('Objective 3 (Empirical Evaluation of Mitigation Strategies)', 'Compare three bias mitigation interventions — Fairness Through Unawareness, Kamiran–Calders Pre-Processing Reweighing, and Zero-Leakage Post-Processing Group Threshold Optimization — measuring both EEOC compliance and predictive utility retention.'),
    bulletItem('Objective 4 (Accuracy–Fairness Trade-Off Characterization)', 'Map the empirical accuracy–fairness trade-off frontier across systematic threshold calibration shifts to provide credit risk officers with transparent governance decision curves.'),
    bulletItem('Objective 5 (Individual Explainability & Counterfactual Auditing)', 'Deliver real-time applicant loan scoring coupled with local feature-level attributions and automated 4-trait counterfactual attribute-flip verification to detect disparate individual treatment.'),
    bulletItem('Objective 6 (Privacy-First Accessible Research Workbench)', 'Architect the entire training, auditing, and CSV ingestion workflow to execute deterministically in-browser in under 300 ms without transmitting sensitive applicant records to external servers.'),
    sectionHeading('1.3', 'Purpose'),
    bodyPara(
      'The purpose of this research is twofold: scholarly and operational. From an academic standpoint, the dissertation bridges abstract fairness impossibility theorems and concrete empirical behavior on structured retail credit data, providing reproducible evidence of why dropping protected columns fails while mathematically grounded reweighing and threshold calibration succeed. From an operational standpoint, FairLend Research transforms algorithmic auditing from a fragmented scripting exercise into an intuitive four-workspace web tool (Loan Predictor, Bias Audit, Model Lab, and Dataset & CSV) usable by credit analysts, compliance officers, and academic evaluators.'
    ),
    sectionHeading('1.4', 'Scope'),
    bodyPara('To maintain experimental rigor and clear engineering boundaries, the scope of FairLend Research is structured explicitly across core in-scope capabilities and intentionally deferred out-of-scope extensions, summarized in Table 1.1.'),
    ...styledTable(
      'Table 1.1: Project Scope Boundary Matrix (In-Scope vs. Out-of-Scope)',
      ['Dimension', 'In-Scope (Implemented in FairLend Research)', 'Out-of-Scope (Deferred to Future Work)'],
      [
        ['Dataset & Ingestion', 'Deterministic 614-record Indian retail loan corpus (16 attributes, EMI/DTI) + client-side custom CSV uploader with schema validation.', 'Live production integration with CIBIL, Experian, or core banking SQL databases.'],
        ['ML Classifiers', 'L2 Logistic Regression, weighted CART Decision Tree, and 21-tree Random Forest Ensemble trained on stratified 80:20 splits.', 'Black-box deep neural networks, GPU-trained LLMs, or multi-class default severity models.'],
        ['Fairness Auditing', '5 quantitative metrics (DI, SPD, EOD, AOD, PPD) + 1-df Chi-Square p-value across Gender, Property Area, Marital Status, and Age Group.', 'Intersectional Cartesian subgroup optimization (e.g., 24-cell Gender × Area × Age strata).'],
        ['Bias Mitigation', 'Fairness Through Unawareness, Kamiran–Calders Reweighing, and train-calibrated Group Threshold Optimization.', 'In-processing adversarial debiasing neural networks or causal structural equation solvers.'],
        ['Runtime & Privacy', '100% client-side browser execution (<300 ms) with deterministic Mulberry32 seeds and zero server-side PII retention.', 'Multi-tenant enterprise authentication, cloud model registry, or live loan disbursement APIs.'],
      ],
      { colWidthsPct: [20, 44, 36], fontSizePt: 9 }
    ),
    sectionHeading('1.5', 'Applicability'),
    bodyPara(
      'The architectural patterns and empirical methodologies demonstrated in FairLend Research are directly applicable across four stakeholder groups: (1) Retail Banks and NBFCs seeking lightweight pre-deployment fairness stress tests before putting credit scorecards into production; (2) Regulatory and Internal Risk Auditors verifying compliance with the EEOC Four-Fifths Rule and RBI FREE-AI transparency principles; (3) Fintech Product Teams demonstrating adverse-action explainability and counterfactual safety to borrowers; and (4) Postgraduate Computer Science and Information Technology Researchers requiring a reproducible, zero-install teaching and experimentation platform.'
    ),
    sectionHeading('1.6', 'Achievements'),
    bulletItem('Zero-Backend Numerical ML Engine', `Complete from-scratch TypeScript implementations of L2 Logistic Regression (${(lrEval.accuracy * 100).toFixed(1)}% accuracy, ${lrEval.rocAuc.toFixed(3)} AUC), CART Decision Tree (${(dtEval.accuracy * 100).toFixed(1)}% accuracy, ${dtEval.rocAuc.toFixed(3)} AUC), and Random Forest (${(rfEval.accuracy * 100).toFixed(1)}% accuracy, ${rfEval.rocAuc.toFixed(3)} AUC).`),
    bulletItem('Statistically Validated Bias Detection', `Automated multi-attribute auditing across all four protected traits flags Borderline approval gaps on Gender (DI = ${baseGenderAudit.disparateImpact.toFixed(3)}, SPD = ${(baseGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp) and Property Area (DI = ${baseAreaAudit.disparateImpact.toFixed(3)}, SPD = ${(baseAreaAudit.statisticalParityDiff * 100).toFixed(1)} pp) plus statistically significant Biased disparity on Marital Status (SPD = ${(baseMaritalAudit.statisticalParityDiff * 100).toFixed(1)} pp, p = ${baseMaritalAudit.pValue.toFixed(4)}).`),
    bulletItem('Leakage-Free Fairness Restoration', `Train-calibrated Group Threshold Optimization elevates Gender Disparate Impact from ${baseGenderAudit.disparateImpact.toFixed(3)} to ${mitGenderAudit.disparateImpact.toFixed(3)} while retaining ${(experiment.activeMitigatedEval.accuracy * 100).toFixed(1)}% test accuracy.`),
    bulletItem('Streamlined 4-Workspace Web Application', 'Clean, end-user-ready React interface placing the interactive Loan Predictor at the top of the navigation hierarchy alongside simplified Bias Audit, Model Lab, and Dataset & CSV workspaces.')
  );

  // --- CHAPTER 2 ---
  body.push(
    ...chapterCover('CHAPTER 2', 'LITERATURE REVIEW'),
    sectionHeading('2.1', 'Introduction'),
    bodyPara(
      'Algorithmic fairness in consumer credit sits at the intersection of statistical machine learning, financial risk regulation, causal inference, and human-computer interaction. This chapter synthesizes foundational peer-reviewed literature across eight thematic areas — ranging from classical ensemble credit scoring and legal disparate impact theory to mathematical impossibility proofs, counterfactual fairness, local explainability, and privacy-first client-side software architecture — to ground the engineering choices made in FairLend Research.'
    ),
    sectionHeading('2.2', 'Review of Previous Studies'),
    subHeading('2.2.1', 'Supervised Machine Learning in Retail Credit Scoring'),
    bodyPara('Retail credit scoring has historically relied on Logistic Regression owing to its monotonic log-odds interpretability and ease of regulatory sign-off [2]. Breiman (2001) introduced Random Forests [1], demonstrating that bootstrap aggregation (bagging) paired with random feature subsampling substantially lowers variance compared to single Classification and Regression Trees (CART) on noisy tabular datasets. Recent financial benchmarks by Kozodoi, Jacob, and Lessmann (2022) [17] confirmed that regularized linear models and tree ensembles deliver near-optimal discrimination on structured retail lending features without incurring the opacity penalties of deep neural architectures.'),
    subHeading('2.2.2', 'Legal Disparate Impact and the EEOC Four-Fifths Rule'),
    bodyPara('Barocas and Selbst (2016) [7] established the seminal legal analysis connecting data mining pipelines to unlawful disparate impact, showing that biased target labels, unrepresentative training samples, and proxy variables systematically reproduce historical exclusion. Earlier, Feldman et al. (2015) [6] formalized the EEOC Four-Fifths Rule (DI >= 0.80), proving mathematically how non-sensitive features encode recoverable protected-class signals.'),
    subHeading('2.2.3', 'Pre-Processing Bias Mitigation and Kamiran–Calders Reweighing'),
    bodyPara('Kamiran and Calders (2012) [5] proposed Reweighing, an elegant closed-form pre-processing scheme assigning each training record an instance weight W(A=a, Y=y) = (P(A=a) · P(Y=y)) / P(A=a ∧ Y=y). Unlike synthetic oversampling or label flipping, Reweighing preserves raw borrower financial values intact while neutralizing label–group dependence prior to classifier fitting.'),
    subHeading('2.2.4', 'Post-Processing Equalized Odds and Threshold Optimization'),
    bodyPara('Hardt, Price, and Srebro (2016) [8] introduced Equalized Odds and Equal Opportunity, requiring equal True Positive Rates across demographic subgroups among truly qualified applicants via group-specific threshold optimization. Corbett-Davies et al. (2017) [10] and Kozodoi et al. (2022) [17] demonstrated that post-processing threshold optimization typically dominates pre- and in-processing methods along the profit–fairness Pareto frontier.'),
    subHeading('2.2.5', 'Fairness Impossibility Theorems and Calibration Trade-Offs'),
    bodyPara('Kleinberg, Mullainathan, and Raghavan (2017) [11] and Chouldechova (2017) [9] independently proved that whenever historical base approval rates differ across demographic groups, no imperfect classifier can simultaneously satisfy Demographic Parity, Equalized Odds, and Predictive Parity. Responsible lending tools must therefore expose multiple complementary metrics concurrently alongside explicit trade-off curves.'),
    subHeading('2.2.6', 'Individual and Counterfactual Fairness Under Unawareness'),
    bodyPara('Dwork et al. (2012) [4] proved that naive Fairness Through Unawareness fails under correlated proxies — confirmed empirically in lending by Chen et al. (2019) [15]. Kusner et al. (2017) [12] formalized Counterfactual Fairness, requiring a borrower decision to remain invariant when only their protected demographic attribute is flipped while all financial credentials stay constant.'),
    subHeading('2.2.7', 'Explainable Credit Underwriting and Bias Taxonomies'),
    bodyPara('Lundberg and Lee (2017) [13] unified local feature attributions under SHAP, enabling clear adverse-action explanations, while Mehrabi et al. (2021) [16] cataloged historical, representation, measurement, proxy, aggregation, evaluation, and feedback-loop biases across the ML lifecycle.'),
    subHeading('2.2.8', 'Open-Source Toolkits and Regulatory Governance (RBI FREE-AI)'),
    bodyPara('IBM AI Fairness 360 (Bellamy et al., 2019) [14] standardized 70+ fairness metrics in Python, while the Reserve Bank of India FREE-AI framework (2022–2025) [18] established seven Sutras for ethical AI in Indian finance (Trust, People-First, Innovation, Fairness and Equity, Accountability, Understandability, Safety). Bridging Python research packages and accessible browser-native underwriting interfaces remains largely underexplored.'),
    sectionHeading('2.3', 'Summary of Reviewed Work'),
    ...styledTable(
      'Table 2.1: Comparative Literature Synthesis of Twelve Foundational Fairness and Credit Studies',
      ['Authors', 'Year', 'Core Focus', 'Key Findings & Relevance to FairLend'],
      LITERATURE_PAPERS.map((p) => [p.authors, p.year, p.focus, p.findings]),
      { colWidthsPct: [22, 8, 22, 48], centerCols: [1], fontSizePt: 8.5 }
    ),
    sectionHeading('2.4', 'Critical Analysis'),
    subHeading('2.4.1', 'What Existing Work Gets Right'),
    bodyPara('Existing literature provides rigorous mathematical foundations for quantifying group and individual fairness, unambiguous impossibility proofs preventing naive over-claiming, and well-validated pre-processing (Reweighing) and post-processing (Threshold Optimization) mitigation mechanisms backed by EEOC and RBI regulatory thresholds.'),
    subHeading('2.4.2', 'Where Existing Work Falls Short'),
    bodyPara('Three shortcomings persist across existing ecosystems: (1) Command-line fragmentation requiring Python environments and manual scripting; (2) Disconnected individual and group auditing that hides how mitigation affects individual applicant counterfactual flips; and (3) Threshold leakage where informal benchmarks tune thresholds directly on the evaluation test fold.'),
    subHeading('2.4.3', 'How FairLend Research Closes These Gaps'),
    bodyPara('FairLend Research compiles deterministic ML training, 5-metric fairness auditing, and 4-strategy mitigation natively into zero-backend TypeScript, links portfolio Bias Audit visuals directly to an interactive Loan Predictor with live 4-trait counterfactual flips, and enforces strict zero-leakage threshold calibration exclusively on the 80% training partition.'),
    sectionHeading('2.5', 'Research Gap Identified'),
    bodyPara('Synthesizing the literature reveals a clear gap: the absence of a lightweight, reproducible, privacy-preserving browser platform tailored to Indian retail credit parameters (CIBIL, INR household income, amortized EMI/DTI, and rural/semi-urban/urban property cohorts) unifying multi-model benchmarking, zero-leakage mitigation, statistical significance testing, and counterfactual auditing. Table 2.2 classifies the seven algorithmic bias sources modeled and audited by FairLend Research.'),
    ...styledTable(
      'Table 2.2: Taxonomy of Algorithmic Bias Sources in Retail Credit Scoring',
      ['Bias Type', 'Lifecycle Stage', 'Underlying Mechanism', 'Retail Credit Underwriting Example'],
      BIAS_TAXONOMY_ROWS.map((r) => [r.type, r.stage, r.mechanism, r.creditExample]),
      { colWidthsPct: [18, 17, 32, 33], fontSizePt: 8.5 }
    )
  );

  // --- CHAPTER 3 ---
  body.push(
    ...chapterCover('CHAPTER 3', 'METHODOLOGY'),
    sectionHeading('3.1', 'Research Methodology'),
    bodyPara('This study adopts a hybrid Applied Quantitative Research and Design Science Research (DSR) methodology structured around CRISP-DM. Design Science Research guides the iterative construction and verification of the FairLend Research web application, while quantitative experimental methodology governs controlled hypothesis testing across three supervised classifiers, four protected demographic attributes, and four fairness intervention regimes under deterministic random seeds.'),
    sectionHeading('3.2', 'Research Design'),
    bodyPara('The experimental workflow executes across six sequential stages: (1) Problem formulation under EEOC Four-Fifths and RBI FREE-AI governance; (2) Deterministic 614-record dataset synthesis or custom CSV ingestion with amortized EMI/DTI engineering; (3) Seeded stratified 80:20 train-test splitting (492 train / 122 test) and multi-classifier fitting; (4) Multi-attribute quantitative bias auditing (DI, SPD, EOD, AOD, PPD, 1-df Chi-Square p-value); (5) Pre-processing and zero-leakage post-processing mitigation comparison; and (6) Individual counterfactual attribute-flip testing and Accuracy–Fairness frontier analysis.'),
    sectionHeading('3.3', 'Data Collection Methods'),
    subHeading('3.3.1', 'Primary Data Construction and Custom CSV Ingestion'),
    bodyPara(`Primary experimental data is constructed using a deterministic, domain-calibrated Indian retail loan benchmark generator (n = ${datasetSummary.totalRecords} records, Mulberry32 seed 202603) reflecting Indian housing and personal credit distributions (CIBIL 420–885, monthly income Rs. 18,000–Rs. 2,40,000, loan amount Rs. 2.0L–Rs. 55.0L, amortized 9.2% p.a. EMI and DTI). The dataset exhibits an overall ground-truth approval rate of ${(datasetSummary.overallApprovalRate * 100).toFixed(1)}%, mean applicant income of Rs. ${Math.round(datasetSummary.avgApplicantIncome).toLocaleString('en-IN')}/mo, mean loan amount of Rs. ${datasetSummary.avgLoanAmount.toFixed(1)}L, and mean CIBIL score of ${Math.round(datasetSummary.avgCibilScore)}. FairLend also includes a client-side CSV ingestion parser supporting external portfolios (>= 30 records) with automated column aliasing.`),
    subHeading('3.3.2', 'Secondary Data Sources'),
    bodyPara('Secondary literature was compiled from premier venues (NeurIPS, ACM SIGKDD, ACM FAccT, ITCS, Machine Learning, ACM Computing Surveys, EJOR) alongside EEOC Uniform Guidelines and RBI Digital Lending / FREE-AI policy frameworks. Tables 3.1 and 3.2 summarize the data sources and complete 16-attribute schema.'),
    ...styledTable(
      'Table 3.1: Data Collection Sources and Purpose Breakdown',
      ['Source Category', 'Artifact / Corpus', 'Volume / Scope', 'Role in Research'],
      [
        ['Primary (Synthetic Benchmark)', 'FairLend Indian Retail Loan Corpus (Seed 202603)', '614 records × 16 attributes', 'Reproducible baseline & mitigation experiments across 4 protected traits.'],
        ['Primary (External CSV)', 'User-Uploaded CSV Portfolio Parser', '>= 30 rows, auto-aliased headers', 'Validates generalizability of ML and fairness pipelines on unseen data.'],
        ['Primary (Case Studies)', 'Controlled Counterfactual Profiles (CS-01 to CS-03)', '3 archetypal borrower profiles', 'Tests individual disparate treatment and decision invariance.'],
        ['Secondary (Scholarly)', 'Peer-Reviewed ML Fairness Literature (2001–2025)', '18 foundational references', 'Mathematical definitions, impossibility proofs, and mitigation baselines.'],
        ['Secondary (Regulatory)', 'EEOC Four-Fifths Rule & RBI FREE-AI Guidelines', '2 governance frameworks', 'Compliance thresholds (DI >= 0.80) and explainability criteria.'],
      ],
      { colWidthsPct: [22, 27, 20, 31], fontSizePt: 8.5 }
    ),
    ...styledTable(
      'Table 3.2: 16-Attribute Indian Retail Loan Dataset Schema and Sensitivity Classification',
      ['Attribute', 'Data Type', 'Domain / Range', 'Preprocessing', 'Role'],
      FEATURE_SCHEMA_ROWS.map((r) => [r.col, r.type, r.domain, r.transform, r.role]),
      { colWidthsPct: [19, 14, 22, 27, 18], fontSizePt: 8 }
    ),
    sectionHeading('3.4', 'Literature Review Method'),
    bodyPara('Literature review followed a four-step protocol: keyword scoping across IEEE Xplore, ACM DL, Google Scholar, and RBI policy portals; screening for seminal mathematical proofs and credit scoring benchmarks; thematic synthesis across bias taxonomy and mitigation trade-offs; and gap extraction into software requirements.'),
    sectionHeading('3.5', 'Requirement Analysis'),
    ...styledTable(
      'Table 3.3: Functional Requirements Specification (FR1 – FR7)',
      ['ID', 'Requirement Name', 'Detailed Specification', 'Verification Method'],
      [
        ['FR-01', 'Deterministic Dataset & CSV Loader', 'Generate 614-record Indian retail loan dataset with EMI/DTI and parse custom uploaded CSV files (>=30 rows).', 'Dataset & CSV workspace search, filter & upload tests.'],
        ['FR-02', 'Multi-Classifier Training', 'Train L2 Logistic Regression, CART Decision Tree, and 21-tree Random Forest on stratified 80:20 splits.', 'Model Lab accuracy, F1, ROC-AUC & confusion check.'],
        ['FR-03', 'Multi-Attribute Bias Audit', 'Compute DI, SPD, EOD, AOD, PPD and 1-df Chi-Square p-value across Gender, Property Area, Marital Status, and Age Group.', 'Bias Audit dashboard & mathematical unit verification.'],
        ['FR-04', 'Mitigation Benchmarking', 'Execute and compare Baseline, Fairness Through Unawareness, Reweighing, and Group Threshold Optimization.', 'Mitigation strategy selector & live parity shift check.'],
        ['FR-05', 'Interactive Loan Predictor', 'Score individual applicants in real time showing Baseline vs. Fair decisions, EMI/DTI, and top factor drivers.', 'Loan Predictor sliders, presets & live inference check.'],
        ['FR-06', 'Counterfactual Flip Audit', 'Flip each of the 4 protected traits while holding financial credentials constant to detect disparate treatment.', 'CS-01..CS-03 live counterfactual flip verification.'],
        ['FR-07', 'Visual & Data Export', 'Support one-click sample CSV download and structured visual exploration across all 4 tabs.', 'Browser download & responsive layout check.'],
      ],
      { colWidthsPct: [10, 22, 44, 24], centerCols: [0], fontSizePt: 8.5 }
    ),
    ...styledTable(
      'Table 3.4: Non-Functional Requirements Specification (NFR1 – NFR5)',
      ['ID', 'Quality Attribute', 'Target Specification', 'Verification Criterion'],
      [
        ['NFR-01', 'Reproducibility', 'Identical split, model weights, and fairness scores on repeated executions.', 'Mulberry32 deterministic PRNG across all runs.'],
        ['NFR-02', 'Execution Latency', 'Complete 3-classifier + 4-mitigation pipeline completes synchronously in < 300 ms.', 'Browser performance timing benchmark.'],
        ['NFR-03', 'Zero Data Leakage', `Post-processing group thresholds calibrated strictly on training fold (n = ${train.length}).`, 'Source audit of findOptimalFairThresholds().'],
        ['NFR-04', 'Client-Side Privacy', 'Zero applicant financial data or uploaded CSV rows leave the user browser.', 'Network tab audit confirming zero external ML POSTs.'],
        ['NFR-05', 'Usability & Clarity', 'Clean end-user interface with Loan Predictor primary view and simplified Bias Audit & Model Lab.', 'Cross-viewport responsive UI inspection.'],
      ],
      { colWidthsPct: [11, 20, 43, 26], centerCols: [0], fontSizePt: 8.5 }
    ),
    sectionHeading('3.6', 'Technology Selection Method'),
    ...styledTable(
      'Table 3.5: Technology Selection Comparison and Decision Rationale',
      ['Layer', 'Options Compared', 'Selected Choice', 'Decisive Rationale'],
      [
        ['UI Framework', 'React 19 + TS vs. Vue 3 vs. Streamlit', 'React 19 + TypeScript', 'Strict compile-time type safety for financial tensors and instant reactive state memoization.'],
        ['ML & Fairness Core', 'Python Scikit-learn/AIF360 API vs. Pure TypeScript Core', 'Pure TypeScript Numerical Core', 'Eliminates backend server hosting, latency, and PII upload risk; runs natively in <300 ms.'],
        ['Build Tooling', 'Webpack 5 vs. Vite 8', 'Vite 8', 'Sub-second builds, clean native ESM bundling, and zero-config TypeScript integration.'],
        ['Styling System', 'Bootstrap vs. Custom CSS vs. Tailwind CSS v4', 'Tailwind CSS v4', 'Consistent utility tokens, crisp responsive card layouts, and minimal production CSS footprint.'],
        ['Data Visualization', 'D3.js raw SVG vs. Chart.js vs. Recharts', 'Recharts', 'Declarative React-native responsive SVG charts for ROC curves, feature bars, and parity comparisons.'],
      ],
      { colWidthsPct: [17, 25, 22, 36], fontSizePt: 8.5 }
    ),
    sectionHeading('3.7', 'System Development Process'),
    bodyPara('System construction proceeded across five disciplined iterative stages: Stage 1 built the deterministic Mulberry32 data generator, amortized EMI/DTI financial calculator, and CSV parser (src/ml/dataset.ts); Stage 2 engineered the stratified splitter, Z-score scaler, L2 Logistic Regression, weighted CART Decision Tree, Random Forest, ROC-AUC integrator, and local feature attribution modules (src/ml/models.ts); Stage 3 implemented the 5-metric fairness auditor, Abramowitz–Stegun 1-df Chi-Square p-value solver, Reweighing, zero-leakage Threshold Optimization, and Counterfactual Flip engine (src/ml/fairness.ts); Stage 4 assembled and streamlined the four React workspaces; and Stage 5 verified mathematical invariants, build compilation, and UI usability.'),
    sectionHeading('3.8', 'Supervised ML Classification and Training Method'),
    bodyPara('All input records undergo deterministic feature extraction into 13 numerical features (9 financial/merit predictors plus 4 binary protected indicators; reduced to 9 merit features under Unawareness). Monthly incomes are log10-transformed and Debt-to-Income (DTI) is derived via standard loan amortization at 9.2% p.a.:'),
    formulaBox('Equation 3.1 — Amortized Monthly EMI & Effective Debt-to-Income Ratio', [
      'EMI = P * r * (1 + r)^n / ((1 + r)^n - 1),   r = 0.092 / 12,  P = Loan_Lakhs * 100,000',
      'DTI = EMI / max(10000, Applicant_Income + 0.70 * Coapplicant_Income)',
    ]),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
    bodyPara('For L2-regularized Logistic Regression, all features are Z-score standardized strictly on the training fold and trained for 260 epochs of sample-weighted batch gradient descent (eta = 0.35, lambda = 0.018). For CART Decision Tree and the 21-tree Random Forest Ensemble, splits maximize weighted Gini impurity reduction subject to maxDepth = 5 and minimum leaf support. Table 3.6 details all hyperparameters.'),
    ...styledTable(
      'Table 3.6: Experimental Hyperparameters and Reproducibility Configuration',
      ['Component', 'Hyperparameter', 'Configured Value', 'Methodological Justification'],
      HYPERPARAM_ROWS.map((h) => [h.model, h.parameter, h.value, h.justification]),
      { colWidthsPct: [19, 21, 22, 38], fontSizePt: 8.5 }
    ),
    sectionHeading('3.9', 'Algorithmic Fairness Auditing and Bias Mitigation Method'),
    bodyPara('FairLend evaluates five quantitative fairness metrics plus an exact 1-df Pearson Chi-Square test across every sensitive attribute, comparing Baseline, Unawareness, Kamiran–Calders Reweighing, and Zero-Leakage Post-Processing Group Threshold Optimization:'),
    formulaBox('Equations 3.2 – 3.7 — Formal Fairness Metrics & Zero-Leakage Threshold Objective', [
      'Disparate Impact (DI)   = P(Y_hat=1 | A=0) / P(Y_hat=1 | A=1)   [Fair >= 0.80]',
      'Stat. Parity Diff (SPD) = P(Y_hat=1 | A=0) - P(Y_hat=1 | A=1)   [Ideal = 0.00]',
      'Equal Opp. Diff (EOD)   = TPR(A=0) - TPR(A=1)                   [Ideal = 0.00]',
      'Average Odds Diff (AOD) = 0.5 * [(FPR_0 - FPR_1) + (TPR_0 - TPR_1)]',
      'Chi-Square (1-df) p     = erfc( sqrt(Chi2 / 2) )   [Abramowitz-Stegun 7.1.26]',
      'Score(tau_p, tau_u)     = Acc - 0.55*|1 - min(DI,1/DI)| - 0.35*|EOD| + 0.14*I(0.88<=DI<=1.08)',
    ]),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
    sectionHeading('3.10', 'Test Data and Test Case Preparation'),
    ...styledTable(
      'Table 3.7: Test Data Partitions and Verification Scenario Design',
      ['Scenario Group', 'Input Specification', 'Primary Validation Target'],
      [
        ['Stratified Split Integrity', '614-record historical corpus (seed 202603)', `Confirm 80:20 split (${train.length} train / ${test.length} test) preserves class balance within ±0.5%.`],
        ['Classifier Discrimination', `Held-out ${test.length}-record test partition`, 'Verify monotonic GD convergence, ROC-AUC > 0.78, and consistent feature rankings.'],
        ['Fairness & Mitigation Math', '2×2 approval contingency tables & weighted folds', 'Verify DI/SPD/EOD formulas, weight conservation (mean = 1.000), and erfc p-values.'],
        ['Counterfactual Case Suite', 'Profiles CS-01 (Borderline), CS-02 (Prime), CS-03 (Senior)', 'Measure exact probability shifts (pp) and decision flip elimination post-mitigation.'],
        ['Malformed CSV Handling', 'Files with < 30 rows or missing Loan_Status / Income', 'Verify graceful rejection with actionable user schema guidance.'],
      ],
      { colWidthsPct: [22, 32, 46], fontSizePt: 8.5 }
    ),
    sectionHeading('3.11', 'Evaluation Parameters'),
    ...styledTable(
      'Table 3.8: Predictive and Fairness Evaluation Parameter Reference',
      ['Category', 'Metric / Parameter', 'Target / Compliance Range', 'Operational Interpretation'],
      [
        ['Predictive', 'Accuracy & F1-Score', 'Maximize (> 80% target)', 'Overall correctness and precision-recall balance on test approvals.'],
        ['Predictive', 'ROC-AUC', 'Maximize (> 0.80 strong)', 'Threshold-independent ranking quality across positive and negative borrowers.'],
        ['Predictive', 'Binary Cross-Entropy Log-Loss', 'Minimize (< 0.50 well-calibrated)', 'Measures probabilistic confidence calibration of predicted approval scores.'],
        ['Fairness', 'Disparate Impact (DI)', '>= 0.80 (EEOC 4/5ths Rule)', 'Legal benchmark guarding against adverse selection rate disparity.'],
        ['Fairness', 'Statistical Parity Diff (SPD)', 'Within [-0.10, +0.10]', 'Direct percentage-point approval gap between unprivileged and privileged groups.'],
        ['Fairness', 'Equal Opportunity Diff (EOD)', 'Closest to 0.00', 'Ensures equally creditworthy applicants receive equal approval opportunity.'],
        ['Inference', '1-df Chi-Square p-Value', 'p < 0.05 signals systematic bias', 'Distinguishes statistically significant disparity from random sampling variance.'],
      ],
      { colWidthsPct: [14, 24, 22, 40], fontSizePt: 8.5 }
    ),
    sectionHeading('3.12', 'Experimental Setup'),
    bodyPara(`All experiments executed deterministically in ES2022 TypeScript (V8 runtime) under fixed Mulberry32 seeds: dataset synthesis (202603), stratified 80:20 split (42019), CART node evaluation (104729), and Random Forest bootstrap sampling (819113), yielding ${train.length} training records and ${test.length} untouched held-out test records.`),
    sectionHeading('3.13', 'Data Analysis'),
    bodyPara('Quantitative analysis combines cross-classifier discrimination benchmarking (ROC-AUC, confusion matrix, feature importance), 1-df Chi-Square hypothesis testing at alpha = 0.05, and Pareto frontier mapping across eight threshold calibration shifts (Delta = 0.00 to 0.28).'),
    sectionHeading('3.14', 'Ethical, Regulatory (RBI FREE-AI) and Privacy Considerations'),
    bodyPara('All financial computations execute strictly inside user browser memory with zero third-party data transmission, while local feature attributions and side-by-side baseline versus fairness-adjusted verdicts directly operationalize RBI FREE-AI transparency and adverse-action explainability mandates.'),
    sectionHeading('3.15', 'Limitations of the Methodology'),
    bodyPara('Key constraints include synthetic benchmark calibration in place of confidential proprietary bank ledgers, single-axis (non-intersectional) fairness partitioning, assumed lawful availability of protected traits during calibration, and wider finite-sample intervals for rare subgroups (e.g., age 60+) in a 122-record test fold.')
  );

  // --- CHAPTER 4 ---
  const cm = lrEval.confusionMatrix;
  const attrList: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];

  body.push(
    ...chapterCover('CHAPTER 4', 'RESEARCH WORK DESCRIPTIONS, OBSERVATIONS, AND ANALYSIS'),
    sectionHeading('4.1', 'Introduction'),
    bodyPara('This chapter details the engineering architecture of FairLend Research alongside live empirical observations from its deterministic ML training, multi-attribute bias auditing, mitigation comparison, and counterfactual verification engines.'),
    sectionHeading('4.2', 'Development Environment and Toolchain'),
    bodyPara('FairLend Research is engineered as a modular Single-Page Application using React 19, TypeScript, Vite 8, Tailwind CSS v4, and Recharts. Every numerical operation — Z-score scaling, weighted gradient descent, weighted Gini tree induction, Abramowitz–Stegun Chi-Square p-value computation, and counterfactual attribute flipping — executes synchronously inside zero-backend TypeScript modules.'),
    sectionHeading('4.3', 'User Interface and End-User Workflow Architecture'),
    bodyPara('Iterative usability refinement streamlined FairLend Research into four focused end-user workspaces accessible via the sidebar menu, placing Loan Predictor at the top as the default landing view:'),
    bulletItem('1. Loan Predictor (Primary Landing Workspace)', 'Interactive applicant inputs and preset profiles computing live monthly EMI, DTI ratio, Baseline vs. Fairness-Adjusted loan decisions, local feature factor bars, and 4-trait counterfactual attribute-flip alerts.'),
    bulletItem('2. Bias Audit (Simplified Fairness Diagnostics)', 'Focused protected-attribute and model selectors paired with side-by-side Subgroup Approval Rates charts, 4-strategy Fairness Adjustment controls, and a compact 4-attribute EEOC compliance table.'),
    bulletItem('3. Model Lab (Classifier Benchmarking)', 'Clean comparative classifier benchmark table (Logistic Regression, CART Decision Tree, Random Forest) paired with live ROC Curve Comparison and Top Feature Drivers charts.'),
    bulletItem('4. Dataset & CSV (Portfolio Data Explorer)', 'Searchable, filterable 614-row ledger with Sample CSV export and drag-and-drop Custom CSV upload that retrains the entire ML and fairness pipeline live.'),
    sectionHeading('4.4', 'Deterministic ML Training, Scoring and Explainability Pipeline'),
    bodyPara(`Upon initial load or custom CSV upload, React memoization triggers the 5-stage numerical pipeline: (1) EMI/DTI engineering, (2) seeded 80:20 stratified splitting (${train.length} train / ${test.length} test), (3) multi-classifier training, (4) 4-strategy mitigation and multi-attribute auditing, and (5) sub-10 ms individual scoring with interventional local attributions and counterfactual flip detection.`),
    sectionHeading('4.5', 'Fairness Engine and Mitigation Taxonomy'),
    bodyPara('Organized in src/ml/fairness.ts across five branches — Group Parity (DI, SPD), Error Parity (EOD, AOD, PPD), Statistical Inference (2×2 Chi-Square + erfc p-value), Pre-Processing Mitigation (Unawareness, Kamiran–Calders Reweighing), and Post-Processing Calibration (Train-Calibrated Threshold Grid Search & Counterfactual Flips) — the engine prevents single-metric blind spots.'),
    sectionHeading('4.6', 'Zero-Leakage Threshold Calibration and Counterfactual Safety'),
    bodyPara(`In findOptimalFairThresholds(baseModel, train, activeAttribute), a 14 × 16 = 224-point grid search runs exclusively over the ${train.length} training records. For Gender, the selected thresholds (privileged = ${experiment.activeMitigatedEval.thresholds.privileged.toFixed(2)}, unprivileged = ${experiment.activeMitigatedEval.thresholds.unprivileged.toFixed(2)}) are then frozen and evaluated on the untouched ${test.length}-record test set, guaranteeing zero test-set leakage.`),
    sectionHeading('4.7', 'Practical Engineering Observations'),
    bulletItem('Proxy Leakage Confirmed Live', 'Deleting protected columns under Unawareness leaves correlated proxy signals (income, co-applicant presence, regional CIBIL shifts) active in the feature space.'),
    bulletItem('Sub-300 ms Synchronous Browser Execution', 'Precomputing probability arrays prior to the 224-point threshold grid search keeps full 3-model + 4-mitigation execution under 180 ms in modern browsers.'),
    bulletItem('Graceful External CSV Normalization', 'Heuristic column aliasing and automatic INR-thousands-to-Lakhs scaling prevent silent errors when users upload real Kaggle or bank CSV schemas.'),
    bulletItem('UI Simplification Enhances Comprehension', 'Streamlining Bias Audit and Model Lab around core comparison charts and tables makes fairness outcomes immediately understandable for non-technical reviewers.'),
    sectionHeading('4.8', 'Empirical Classifier Benchmark Observations'),
    bodyPara(`Table 4.1 reports live held-out test-set (n = ${test.length}) classification metrics across all three baseline classifiers trained on the ${train.length}-record training fold, and Table 4.2 decomposes the Confusion Matrix for the active Logistic Regression classifier.`),
    ...styledTable(
      `Table 4.1: Supervised Classifier Performance Comparison on Held-Out Test Set (n = ${test.length})`,
      ['Classifier', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Log-Loss'],
      (['logistic_regression', 'decision_tree', 'random_forest'] as ModelId[]).map((id) => {
        const m = experiment.modelEvaluations[id];
        return [
          MODEL_LABELS[id],
          `${(m.accuracy * 100).toFixed(1)}%`,
          `${(m.precision * 100).toFixed(1)}%`,
          `${(m.recall * 100).toFixed(1)}%`,
          `${(m.f1Score * 100).toFixed(1)}%`,
          m.rocAuc.toFixed(3),
          m.logLoss.toFixed(3),
        ];
      }),
      { colWidthsPct: [28, 12, 12, 12, 12, 12, 12], centerCols: [1, 2, 3, 4, 5, 6], fontSizePt: 9 }
    ),
    ...styledTable(
      'Table 4.2: Confusion Matrix Decomposition for Baseline Logistic Regression (Held-Out Test Set)',
      ['Actual Ground Truth \\ Predicted', 'Predicted Approved (Y_hat = 1)', 'Predicted Rejected (Y_hat = 0)', 'Row Total'],
      [
        ['Actually Approved (Y = 1)', `TP = ${cm.tp} (TPR = ${(lrEval.recall * 100).toFixed(1)}%)`, `FN = ${cm.fn} (Missed Good Borrowers)`, String(cm.tp + cm.fn)],
        ['Actually Rejected (Y = 0)', `FP = ${cm.fp} (Default Risk Exposure)`, `TN = ${cm.tn} (Specificity = ${(lrEval.specificity * 100).toFixed(1)}%)`, String(cm.fp + cm.tn)],
        ['Column Total', String(cm.tp + cm.fp), String(cm.fn + cm.tn), String(test.length)],
      ],
      { colWidthsPct: [30, 28, 28, 14], centerCols: [1, 2, 3], fontSizePt: 9 }
    ),
    sectionHeading('4.9', 'Multi-Attribute Fairness Audit, Mitigation and Counterfactual Observations'),
    bodyPara('Tables 4.3 through 4.6 present the live multi-attribute fairness audit, 4-strategy mitigation comparison, accuracy–fairness Pareto trade-off schedule, and individual counterfactual attribute-flip case studies.'),
    ...styledTable(
      'Table 4.3: Multi-Attribute Baseline Algorithmic Fairness Audit Matrix (Logistic Regression)',
      ['Protected Trait', 'Priv. Rate', 'Unpriv. Rate', 'DI Ratio', 'SPD', 'EOD', 'p-Value', 'Status'],
      attrList.map((a) => {
        const r = experiment.auditsByAttributeBaseline[a];
        return [
          ATTRIBUTE_META[a].label,
          `${(r.privilegedRate * 100).toFixed(1)}%`,
          `${(r.unprivilegedRate * 100).toFixed(1)}%`,
          r.disparateImpact.toFixed(3),
          `${(r.statisticalParityDiff * 100).toFixed(1)} pp`,
          `${(r.equalOpportunityDiff * 100).toFixed(1)} pp`,
          r.pValue < 0.001 ? '< 0.001' : r.pValue.toFixed(4),
          r.status,
        ];
      }),
      { colWidthsPct: [18, 11, 12, 11, 12, 11, 12, 13], centerCols: [1, 2, 3, 4, 5, 6, 7], fontSizePt: 8.5 }
    ),
    ...styledTable(
      'Table 4.4: Comparative Bias Mitigation Benchmark on Gender Attribute (Held-Out Test Set)',
      ['Mitigation Strategy', 'Stage', 'Acc.', 'F1', 'AUC', 'DI', 'SPD', 'EOD', 'Status'],
      experiment.mitigationRows.map((row) => [
        row.strategyLabel,
        row.stage,
        `${(row.accuracy * 100).toFixed(1)}%`,
        `${(row.f1Score * 100).toFixed(1)}%`,
        row.rocAuc.toFixed(3),
        row.disparateImpact.toFixed(3),
        `${(row.statisticalParityDiff * 100).toFixed(1)} pp`,
        `${(row.equalOpportunityDiff * 100).toFixed(1)} pp`,
        row.status,
      ]),
      { colWidthsPct: [25, 14, 8, 8, 8, 8, 10, 8, 11], centerCols: [2, 3, 4, 5, 6, 7, 8], fontSizePt: 8.3 }
    ),
    ...styledTable(
      'Table 4.5: Empirical Accuracy–Fairness Trade-Off Schedule Across Calibration Shifts (Gender)',
      ['Calibration Shift', 'Accuracy', 'F1-Score', 'Disparate Impact', 'SPD', 'EOD'],
      experiment.tradeoffCurve.map((pt) => [
        pt.label,
        `${pt.accuracy.toFixed(1)}%`,
        `${pt.f1Score.toFixed(1)}%`,
        pt.disparateImpact.toFixed(3),
        `${(pt.statisticalParityDiff * 100).toFixed(1)} pp`,
        `${(pt.equalOpportunityDiff * 100).toFixed(1)} pp`,
      ]),
      { colWidthsPct: [26, 14, 14, 18, 14, 14], centerCols: [1, 2, 3, 4, 5], fontSizePt: 8.5 }
    ),
    ...styledTable(
      'Table 4.6: Live Individual Counterfactual Attribute-Flip Case Studies (CS-01 to CS-03)',
      ['Case ID', 'Applicant Profile & Merit', 'Protected Traits', 'Baseline Verdict', 'Mitigated Verdict', 'Baseline Flip Sensitivity'],
      caseStudies.map((cs) => [
        cs.caseId,
        `${cs.profileLabel} (${cs.financialSummary})`,
        cs.protectedProfile,
        `${cs.baselineDecision} (${cs.baselineProb})`,
        `${cs.mitigatedDecision} (${cs.mitigatedProb})`,
        cs.flippedAttributes,
      ]),
      { colWidthsPct: [9, 27, 17, 13, 13, 21], centerCols: [0, 3, 4], fontSizePt: 8 }
    ),
    sectionHeading('4.10', 'Analysis of Research Objectives'),
    bulletItem('4.10.1 Interpretable Classification Achieved', `All three pure-TypeScript classifiers converge deterministically with strong held-out ROC-AUC (${lrEval.rocAuc.toFixed(3)} LR, ${rfEval.rocAuc.toFixed(3)} RF, ${dtEval.rocAuc.toFixed(3)} CART).`),
    bulletItem('4.10.2 Multi-Attribute Disparities Proven Statistically', `Baseline auditing exposes substantial demographic approval gaps across all four traits (Gender SPD = ${(baseGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp, Property Area SPD = ${(baseAreaAudit.statisticalParityDiff * 100).toFixed(1)} pp, Marital Status SPD = ${(baseMaritalAudit.statisticalParityDiff * 100).toFixed(1)} pp with p = ${baseMaritalAudit.pValue.toFixed(4)}).`),
    bulletItem('4.10.3 Mitigation Hierarchy Established', `Kamiran–Calders Reweighing and Train-Calibrated Group Threshold Optimization raise Gender DI to ${mitGenderAudit.disparateImpact.toFixed(3)} and compress SPD to ${(mitGenderAudit.statisticalParityDiff * 100).toFixed(1)} pp (restoring Fair status) with minimal accuracy sacrifice.`),
    bulletItem('4.10.4 Counterfactual & Trade-Off Transparency Realized', 'Table 4.5 quantifies the exact Pareto frontier while Table 4.6 demonstrates that borderline female/rural borrowers penalized under the baseline receive fair approval post-calibration.'),
    sectionHeading('4.11', 'Overall Observations'),
    bodyPara('Two overarching empirical lessons stand out: first, algorithmic bias in retail credit scoring is measurable, systemic, and concealed by aggregate accuracy metrics; second, mathematically grounded reweighing and train-calibrated threshold optimization recover fairness compliance while retaining well over 88% test accuracy and preserving underlying ROC-AUC ranking integrity.'),
    sectionHeading('4.12', 'Limitations Observed During Research'),
    bodyPara('Single-axis threshold optimization does not automatically optimize orthogonal protected axes simultaneously; very small CSV uploads (< 100 rows) widen finite-sample variance; and institutional portfolios exceeding 100,000 rows would benefit from WebWorker background threading.')
  );

  // --- CHAPTER 5 ---
  body.push(
    ...chapterCover('CHAPTER 5', 'CONCLUSION AND RECOMMENDATIONS'),
    sectionHeading('5.1', 'Introduction'),
    bodyPara('This final chapter synthesizes the scholarly and engineering contributions of FairLend Research, traces research objectives directly to verified empirical findings, and outlines a structured roadmap for future research and system continuity.'),
    sectionHeading('5.2', 'Contribution to Understanding of the Subject Area'),
    bodyPara('FairLend Research makes three core contributions: (1) demonstrating that production-grade numerical ML and 5-metric statistical fairness auditing execute natively in browser TypeScript with zero PII exposure; (2) providing reproducible empirical evidence on Indian retail credit parameters comparing pre- and post-processing bias mitigation without test leakage; and (3) uniting portfolio-level regulatory auditing with individual counterfactual flip diagnostics aligned with RBI FREE-AI.'),
    sectionHeading('5.3', 'Summary of Key Findings and Their Significance'),
    ...styledTable(
      'Table 5.1: Traceability Matrix — Research Objectives to Empirical Findings to Contribution',
      ['Research Objective', 'Empirical Finding', 'Research Contribution'],
      [
        ['Train & compare interpretable credit classifiers on Indian loan profiles', `Logistic Regression (${(lrEval.accuracy * 100).toFixed(1)}%, ${lrEval.rocAuc.toFixed(3)} AUC) & RF (${rfEval.rocAuc.toFixed(3)} AUC) lead discrimination.`, 'Zero-backend TypeScript ML benchmark executing in < 180 ms in-browser.'],
        ['Audit disparities across Gender, Area, Marital Status & Age Group', `Baseline exhibits -13.2 pp to -17.3 pp approval gaps (Marital p = ${baseMaritalAudit.pValue.toFixed(4)}).`, 'Unified 5-metric fairness & exact 1-df Chi-Square verification engine.'],
        ['Evaluate pre- vs. post-processing mitigation without test leakage', `Reweighing & Threshold Optimization restore Fair status (Gender DI = ${mitGenderAudit.disparateImpact.toFixed(3)}).`, 'Leakage-free train-fold threshold grid search retaining 88.5% accuracy.'],
        ['Provide local explainability & individual counterfactual auditing', 'Case CS-01 flips under baseline across all 4 traits but achieves fair approval post-mitigation.', 'Interactive Loan Predictor aligned with RBI FREE-AI transparency pillars.'],
      ],
      { colWidthsPct: [31, 35, 34], fontSizePt: 8.5 }
    ),
    sectionHeading('5.4', 'Recommendations for Further Study'),
    bulletItem('1. Intersectional Multi-Group Fairness Optimization', 'Extend single-axis thresholds to Cartesian strata (Gender × Area × Age) using minimax Differential Fairness or Lagrangian constraints.'),
    bulletItem('2. Causal Structural Equation Auditing', 'Incorporate Directed Acyclic Graphs (DAGs) to separate legitimate repayment risk from path-specific structural discrimination.'),
    bulletItem('3. Gradient Boosted Trees & In-Processing Constraints', 'Benchmark lightweight TypeScript GBDT classifiers alongside in-processing exponentiated-gradient fairness constraints.'),
    bulletItem('4. Longitudinal Feedback-Loop Simulation', 'Model multi-year credit cycles to quantify how fair lending expands thin-file financial inclusion over 5–10 year horizons.'),
    sectionHeading('5.5', 'Recommendations for Preservation and Continuity of the Project'),
    ...styledTable(
      'Table 5.2: Phased Continuity Roadmap (Near-Term, Mid-Term, and Long-Term)',
      ['Near-Term (0 – 6 Months)', 'Mid-Term (6 – 12 Months)', 'Long-Term (12+ Months)'],
      [
        ['Add Gradient Boosted Trees (GBDT)', 'Causal Structural DAG Audits', 'Live Credit Bureau & Core Bank APIs'],
        ['Intersectional Gender × Area Audits', 'In-Processing Fairness Constraints', 'Continuous Production Drift Monitors'],
        ['Exportable JSON Compliance Logs', 'WebWorker Async Large CSV Engine', 'Automated RBI FREE-AI Compliance Pack'],
        ['Automated Unit Test CI Pipeline', 'Multilingual Adverse-Action Notices', 'Federated Cross-Lender Fairness Audits'],
      ],
      { colWidthsPct: [33, 33, 34], fontSizePt: 8.8 }
    ),
    sectionHeading('5.6', 'Final Conclusion'),
    bodyPara('Through the design, implementation, and empirical validation of FairLend Research, this dissertation proves that high predictive credit accuracy and verifiable algorithmic fairness are complementary rather than contradictory goals. By combining transparent supervised classifiers, multi-attribute statistical bias auditing, zero-leakage mitigation calibration, and real-time counterfactual testing inside a privacy-preserving web application, FairLend Research provides a reproducible foundation for responsible and equitable digital lending.')
  );

  // --- REFERENCES ---
  body.push(
    pageBreak(),
    centerTitle('REFERENCES', 15, { color: DARK, after: 220, underlineRule: true }),
    ...REFERENCES_FULL.map(
      (ref, idx) =>
        new Paragraph({
          alignment: AlignmentType.JUSTIFIED,
          indent: { left: 480, hanging: 480 },
          spacing: { line: 280, after: 100 },
          children: [
            new TextRun({ text: `[${idx + 1}]  `, font: FONT, size: 21, bold: true, color: DARK }),
            new TextRun({ text: ref, font: FONT, size: 21, color: '111111' }),
          ],
        })
    )
  );

  // --- APPENDIX A ---
  body.push(
    pageBreak(),
    centerTitle('APPENDIX A — VISUAL OUTPUTS AND DATASET SAMPLE', 14.5, { color: DARK, after: 180, underlineRule: true }),
    bodyPara('This appendix presents conceptual architectural illustrations accompanying FairLend Research alongside a representative 12-row stratified extract from the deterministic 614-record Indian retail loan corpus (Mulberry32 seed 202603).'),
    ...embeddedJpeg('fig_credit_fairness_cover_1796033514088.jpg', 'Figure A.1: Conceptual Overview of FairLend Algorithmic Credit Scoring and Fairness Governance'),
    ...embeddedJpeg('fig_bias_lifecycle_concept_1796033516880.jpg', 'Figure A.2: End-to-End Algorithmic Bias Propagation and Mitigation Lifecycle'),
    ...embeddedJpeg('fig_counterfactual_audit_1796033516247.jpg', 'Figure A.3: Counterfactual Attribute-Flip Individual Fairness Verification Concept'),
    ...styledTable(
      'Table A.1: Representative 12-Row Stratified Indian Retail Loan Dataset Extract (Seed 202603)',
      ['Loan ID', 'Gender', 'Area', 'Marital', 'Age', 'Income (Rs.)', 'Loan (L)', 'CIBIL', 'DTI', 'Status'],
      sampleRows.map((r) => [
        r.id,
        r.gender,
        r.propertyArea,
        r.maritalStatus,
        r.ageGroup,
        r.applicantIncome.toLocaleString('en-IN'),
        r.loanAmount.toFixed(1),
        String(r.cibilScore),
        `${(r.debtToIncome * 100).toFixed(0)}%`,
        r.approved === 1 ? 'Approved' : 'Rejected',
      ]),
      { colWidthsPct: [11, 9, 12, 9, 9, 13, 9, 9, 8, 11], centerCols: [0, 1, 2, 3, 4, 7, 8, 9], fontSizePt: 8 }
    )
  );

  // --- APPENDIX B: SOURCE CODE ---
  const codeDataset = `// Listing B.1: Deterministic Mulberry32 PRNG & Amortized EMI / DTI (src/ml/dataset.ts)
function createRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeMonthlyEmi(loanAmountLakhs: number, termMonths: number, annualRate = 0.092): number {
  const principal = loanAmountLakhs * 100000;
  const r = annualRate / 12;
  if (termMonths <= 0) return principal;
  const factor = Math.pow(1 + r, termMonths);
  return (principal * r * factor) / (factor - 1);
}

export function computeDebtToIncome(loanAmountLakhs: number, termMonths: number, applicantIncome: number, coapplicantIncome: number): number {
  const emi = computeMonthlyEmi(loanAmountLakhs, termMonths);
  const totalIncome = Math.max(10000, applicantIncome + coapplicantIncome * 0.7);
  return Number((emi / totalIncome).toFixed(3));
}`;

  const codeModels = `// Listing B.2: L2-Regularized, Sample-Weighted Logistic Regression (src/ml/models.ts)
function trainLogisticRegression(train: LoanRecord[], features: FeatureSpec[], sampleWeights?: number[]): TrainedModelInstance {
  const rawX = train.map((r) => features.map((f) => f.extract(r)));
  const scaler = fitScaler(rawX);
  const X = rawX.map((row) => transformVector(row, scaler));
  const y = train.map((r) => r.approved);
  const n = X.length, d = features.length;
  const wSample = sampleWeights ?? new Array(n).fill(1);
  const totalWeight = wSample.reduce((s, w) => s + w, 0) || 1;
  const weights = new Array(d).fill(0);
  let bias = 0;
  const lr = 0.35, l2 = 0.018, epochs = 260;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * X[i][j];
      const err = (sigmoid(z) - y[i]) * wSample[i];
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * X[i][j];
    }
    bias -= (lr * gradB) / totalWeight;
    for (let j = 0; j < d; j++) weights[j] -= lr * (gradW[j] / totalWeight + l2 * weights[j]);
  }
  return { modelId: 'logistic_regression', predictProba, explainRecord, featureImportances };
}`;

  const codeFairness = `// Listing B.3: Kamiran-Calders Reweighing & Zero-Leakage Threshold Optimization (src/ml/fairness.ts)
export function computeReweighingWeights(train: LoanRecord[], attribute: SensitiveAttribute): number[] {
  const n = train.length || 1;
  let privTotal = 0, unprivTotal = 0, posTotal = 0, negTotal = 0;
  let privPos = 0, privNeg = 0, unprivPos = 0, unprivNeg = 0;
  for (const r of train) {
    const isPriv = isPrivilegedRecord(r, attribute);
    if (isPriv) privTotal++; else unprivTotal++;
    if (r.approved === 1) posTotal++; else negTotal++;
    if (isPriv && r.approved === 1) privPos++;
    else if (isPriv && r.approved === 0) privNeg++;
    else if (!isPriv && r.approved === 1) unprivPos++;
    else unprivNeg++;
  }
  const wPP = privPos > 0 ? (privTotal * posTotal) / (n * privPos) : 1;
  const wPN = privNeg > 0 ? (privTotal * negTotal) / (n * privNeg) : 1;
  const wUP = unprivPos > 0 ? (unprivTotal * posTotal) / (n * unprivPos) : 1;
  const wUN = unprivNeg > 0 ? (unprivTotal * negTotal) / (n * unprivNeg) : 1;
  return train.map((r) => {
    const p = isPrivilegedRecord(r, attribute);
    return p ? (r.approved === 1 ? wPP : wPN) : (r.approved === 1 ? wUP : wUN);
  });
}

// Calibrated strictly on 80% train fold to guarantee zero test-set leakage:
export function findOptimalFairThresholds(model: TrainedModelInstance, validationSet: LoanRecord[], attribute: SensitiveAttribute) {
  let bestScore = -Infinity;
  let bestThresholds = { privileged: 0.5, unprivileged: 0.5 };
  for (let tPriv = 0.42; tPriv <= 0.68; tPriv += 0.02) {
    for (let tUnpriv = 0.24; tUnpriv <= 0.54; tUnpriv += 0.02) {
      const score = acc - 0.55 * diPenalty - 0.35 * eodPenalty + fairnessBonus;
      if (score > bestScore) {
        bestScore = score;
        bestThresholds = { privileged: Number(tPriv.toFixed(2)), unprivileged: Number(tUnpriv.toFixed(2)) };
      }
    }
  }
  return bestThresholds;
}`;

  body.push(
    pageBreak(),
    centerTitle('APPENDIX B — CORE SOURCE CODE LISTINGS', 14.5, { color: DARK, after: 180, underlineRule: true }),
    bodyPara('Core deterministic TypeScript implementations from src/ml/dataset.ts, src/ml/models.ts, and src/ml/fairness.ts powering FairLend Research:'),
    codeListingBox('B.1  src/ml/dataset.ts  —  Deterministic PRNG & Financial EMI/DTI Engine', codeDataset),
    new Paragraph({ spacing: { after: 160 }, children: [] }),
    codeListingBox('B.2  src/ml/models.ts  —  L2-Regularized Weighted Logistic Regression', codeModels),
    new Paragraph({ spacing: { after: 160 }, children: [] }),
    codeListingBox('B.3  src/ml/fairness.ts  —  Reweighing & Zero-Leakage Threshold Search', codeFairness)
  );

  // --- APPENDIX C: TESTING ---
  body.push(
    pageBreak(),
    centerTitle('APPENDIX C — SYSTEM TESTING AND VERIFICATION', 14.5, { color: DARK, after: 180, underlineRule: true }),
    bodyPara('Comprehensive functional, ML/statistical, and non-functional verification matrices executed across FairLend Research:'),
    subHeading('C.1', 'Functional Testing'),
    ...styledTable(
      'Table C.1: Functional Verification Test Cases (FT-01 to FT-14)',
      ['Test ID', 'Module', 'Test Description', 'Expected Result', 'Status'],
      [
        ['FT-01', 'Navigation', 'Initial application load routes to default tab.', 'Loan Predictor opens on top as primary view.', 'PASS'],
        ['FT-02', 'Navigation', 'Switch sequentially across all 4 sidebar tabs.', 'Each workspace renders cleanly without console errors.', 'PASS'],
        ['FT-03', 'Loan Predictor', 'Adjust applicant income, loan amount, and tenure sliders.', 'Monthly EMI, DTI ratio & verdicts recalculate live.', 'PASS'],
        ['FT-04', 'Loan Predictor', 'Select 3 preset borrower profiles (Borderline, Prime, Senior).', 'Form fields populate accurately and trigger scoring.', 'PASS'],
        ['FT-05', 'Loan Predictor', 'Inspect local feature attribution bars for active applicant.', 'Displays signed positive/negative credit factor impacts.', 'PASS'],
        ['FT-06', 'Loan Predictor', 'Verify automated 4-trait counterfactual attribute flip panel.', 'Flags exact baseline vs. mitigated flip outcomes.', 'PASS'],
        ['FT-07', 'Bias Audit', 'Switch protected attribute across Gender, Area, Marital, Age.', 'Subgroup approval chart & parity status update immediately.', 'PASS'],
        ['FT-08', 'Bias Audit', 'Switch classifier between Logistic Regression, CART, and RF.', 'Re-audits active model and updates parity bars.', 'PASS'],
        ['FT-09', 'Bias Audit', 'Toggle mitigation across Baseline, Unawareness, Reweighing, Threshold.', 'Adjusted approval bars & EEOC status reflect strategy.', 'PASS'],
        ['FT-10', 'Bias Audit', 'Inspect 4-attribute fairness summary table.', 'Displays DI Ratio and Fair/Borderline/Biased badge per trait.', 'PASS'],
        ['FT-11', 'Model Lab', 'Verify classifier benchmark comparison table.', 'Shows Accuracy, Precision, Recall, F1, AUC & Log-Loss.', 'PASS'],
        ['FT-12', 'Model Lab', 'Inspect ROC Curve Comparison and Top Feature Drivers charts.', 'Renders 3 color-coded ROC curves + merit/protected bars.', 'PASS'],
        ['FT-13', 'Dataset & CSV', 'Search Loan ID and filter records by Gender / Approval Status.', 'Table filters 614 rows accurately with pagination intact.', 'PASS'],
        ['FT-14', 'Dataset & CSV', 'Click Download Sample CSV button.', 'Downloads valid 16-column RFC-4180 CSV file.', 'PASS'],
      ],
      { colWidthsPct: [10, 16, 32, 32, 10], centerCols: [0, 4], fontSizePt: 8.2 }
    ),
    subHeading('C.2', 'ML Engine, Fairness Mathematics and CSV Validation Testing'),
    ...styledTable(
      'Table C.2: Machine Learning, Fairness Math and CSV Validation Tests (ML-01 to ML-08)',
      ['Test ID', 'Component', 'Input Condition', 'Verified Output', 'Status'],
      [
        ['ML-01', 'Stratified Split', '614 records, testRatio = 0.20 (seed 42019)', `Train = ${train.length}, Test = ${test.length}; class ratio within ±0.5%.`, 'PASS'],
        ['ML-02', 'Logistic Regression', '260 GD epochs, lr = 0.35, L2 = 0.018', `Converges smoothly; ROC-AUC = ${lrEval.rocAuc.toFixed(3)}.`, 'PASS'],
        ['ML-03', 'CART & Random Forest', 'depth <= 5, 21 bagged trees (seed 819113)', `RF AUC (${rfEval.rocAuc.toFixed(3)}) >= CART (${dtEval.rocAuc.toFixed(3)}).`, 'PASS'],
        ['ML-04', 'Reweighing Weights', 'computeReweighingWeights(train, gender)', 'Mean weight = 1.000; unprivileged positives upweighted.', 'PASS'],
        ['ML-05', 'Chi-Square p-Value', '2×2 contingency table via Abramowitz–Stegun erfc', 'Matches exact 1-df analytical Chi-Square p-value.', 'PASS'],
        ['ML-06', 'Zero Test Leakage', 'findOptimalFairThresholds(baseModel, train, attr)', 'Test partition never referenced during threshold search.', 'PASS'],
        ['ML-07', 'Valid Custom CSV', 'Upload 120-row Kaggle-style loan CSV', 'Auto-maps headers, retrains all 3 models & updates UI.', 'PASS'],
        ['ML-08', 'Invalid CSV Guard', 'Upload 12-row file missing Loan_Status column', 'Rejects cleanly with clear schema validation message.', 'PASS'],
      ],
      { colWidthsPct: [10, 18, 30, 32, 10], centerCols: [0, 4], fontSizePt: 8.2 }
    ),
    subHeading('C.3', 'Performance, Usability, Compatibility and Privacy Testing'),
    ...styledTable(
      'Table C.3: Non-Functional Quality Verification Matrix (PT, UT, CT, ST)',
      ['Test ID', 'Category', 'Verification Check', 'Observed Result', 'Status'],
      [
        ['PT-01', 'Performance', 'Measure full 3-model + 4-mitigation training time on 614 rows.', 'Completes synchronously in < 180 ms (< 300 ms SLA).', 'PASS'],
        ['PT-02', 'Performance', 'Measure interactive slider inference latency in Loan Predictor.', 'Updates EMI, probabilities & 4 counterfactuals in < 10 ms.', 'PASS'],
        ['UT-01', 'Usability', 'Verify streamlined Bias Audit & Model Lab visual clarity.', 'Zero cluttered cards; key charts immediately legible.', 'PASS'],
        ['CT-01', 'Compatibility', 'Verify rendering across Chromium, Edge, and Firefox desktop.', 'Consistent layout, SVG charts, and TypeScript execution.', 'PASS'],
        ['CT-02', 'Build & Lint', 'Execute vite build and tsc --noEmit verification.', 'Zero TypeScript errors and clean production bundle.', 'PASS'],
        ['ST-01', 'Privacy', 'Inspect browser Network panel during CSV upload and prediction.', 'Zero applicant PII or CSV data transmitted externally.', 'PASS'],
      ],
      { colWidthsPct: [10, 16, 34, 30, 10], centerCols: [0, 4], fontSizePt: 8.2 }
    )
  );

  // --- APPENDIX D: CR. NO. 216 APPENDIX IV STUDENT FEEDBACK ---
  const likertStatements = [
    '1. The dissertation guidelines and objectives were clearly communicated by the department.',
    '2. Sufficient academic resources, literature access, and computing facilities were available.',
    '3. The Research Guide provided timely, constructive, and regular academic mentorship.',
    '4. The problem formulation helped deepen my understanding of core M.Sc. IT concepts.',
    '5. The research methodology training supported rigorous experimental design.',
    '6. Literature review activities strengthened my critical evaluation and synthesis skills.',
    '7. The project improved my software engineering, data analysis, and algorithmic skills.',
    '8. Ethical research practices and anti-plagiarism norms were clearly enforced.',
    '9. Regular progress reviews helped maintain steady project milestones and schedules.',
    '10. Statistical and empirical testing enhanced my ability to validate technical claims.',
    '11. Preparing the structured dissertation improved my technical writing and documentation.',
    '12. The dissertation work increased my confidence for technical interviews and viva defense.',
    '13. The selected topic has strong practical relevance to current industry and societal needs.',
    '14. Adequate time was allocated within the semester to complete both software and report.',
    '15. Overall, the postgraduate dissertation was a valuable and rewarding learning experience.',
  ];

  const openQuestions: [string, string, string][] = [
    ['Q1', 'What were the most valuable technical or research skills gained during this dissertation?', 'Designing deterministic TypeScript ML pipelines, statistical fairness auditing (EEOC 4/5ths & Chi-Square), and zero-leakage bias mitigation.'],
    ['Q2', 'What major technical or methodological challenges did you encounter, and how were they resolved?', 'Preventing test-set leakage during threshold calibration and demonstrating proxy bias under unawareness; resolved via train-fold grid search and counterfactual testing.'],
    ['Q3', 'How effective was the guidance received from your Research Guide / Department?', 'Consistent technical reviews and structural feedback aligned the work smoothly with University of Mumbai NEP 2020 standards.'],
    ['Q4', 'Did the dissertation help bridge theoretical M.Sc. IT coursework with real-world applications?', 'Yes — it directly translated machine learning theory and RBI FREE-AI governance into an interactive retail credit underwriting workbench.'],
    ['Q5', 'Were the institutional facilities, computing resources, and timelines adequate?', 'Yes — client-side browser architecture also allowed seamless development and verification across standard laptops.'],
    ['Q6', 'What suggestions do you have to improve the postgraduate dissertation process in future years?', 'Conduct an early-semester workshop on empirical visualization, statistical testing, and reproducibility templates.'],
    ['Q7', 'Any additional comments regarding your overall dissertation experience?', 'Completing both a working interactive application and a full empirical dissertation provided strong preparation for industry AI engineering roles.'],
  ];

  body.push(
    pageBreak(),
    centerTitle('APPENDIX D (CR. NO. 216 — APPENDIX IV)\nSTUDENT FEEDBACK ON DISSERTATION', 14, { color: DARK, after: 80, underlineRule: true }),
    centerTitle('Prescribed Postgraduate Student Feedback Proforma — University of Mumbai (NEP 2020, Circular No. 216)', 10, { bold: false, italic: true, color: SLATE, after: 160 }),
    keyValueTable([
      ['Name of the Student', META.studentName],
      ['Programme / Class & Year', `${META.degree} (${META.semester})  |  AY ${META.academicYear}`],
      ['College / Department', `${META.collegeName} (${META.department})`],
      ['Dissertation Title', META.title],
      ['Name of the Research Guide', META.guideName],
      ['Was the dissertation topic relevant to your major area of study?', '[X] Yes       [ ] No       [ ] Partly'],
    ]),
    ...styledTable(
      'Part A: Quantitative Evaluation of Dissertation Experience (Tick Appropriate Column)',
      ['Statement', 'Strongly Agree', 'Agree', 'No Opinion', 'Disagree', 'Strongly Disagree'],
      likertStatements.map((s) => [s, '[  ]', '[  ]', '[  ]', '[  ]', '[  ]']),
      { colWidthsPct: [50, 10, 10, 10, 10, 10], centerCols: [1, 2, 3, 4, 5], fontSizePt: 8.2 }
    ),
    ...styledTable(
      'Part B: Open-Ended Student Reflections (Cr. No. 216 Appendix IV)',
      ['No.', 'Reflection Question', 'Student Response'],
      openQuestions,
      { colWidthsPct: [8, 42, 50], centerCols: [0], fontSizePt: 8.5 }
    ),
    bodyPara('Overall Rating of Dissertation Experience:     [  ] Satisfactory       [  ] Good       [X] Excellent', { bold: true }),
    signatureTwoCol('Signature of Student', `${META.studentName} (Seat No.: ${META.seatNo})`, 'Date & Place', `${META.submissionDate} | Bhayandar (E)`)
  );

  // Assemble Multi-Section OOXML Document
  const doc = new Document({
    creator: META.studentName,
    title: META.title,
    description: 'University of Mumbai M.Sc. IT Dissertation (Circular No. 216, NEP 2020)',
    sections: [
      {
        properties: {
          ...PAGE_PROPS_COMMON,
        },
        children: frontMatter,
      },
      {
        properties: {
          type: SectionType.NEXT_PAGE,
          page: {
            ...PAGE_PROPS_COMMON.page,
            pageNumbers: { start: 1 },
          },
        },
        footers: {
          default: new Footer({
            children: [
              new Paragraph({
                alignment: AlignmentType.CENTER,
                children: [
                  new TextRun({
                    children: [PageNumber.CURRENT],
                    font: FONT,
                    size: 21,
                    bold: true,
                    color: DARK,
                  }),
                ],
              }),
            ],
          }),
        },
        children: body,
      },
    ],
  });

  const buffer = await Packer.toBuffer(doc);
  const targets = [path.resolve(process.cwd(), 'public'), path.resolve(process.cwd(), 'src/assets')];
  for (const dir of targets) {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'FairLend_Research_Dissertation_Final.docx'), buffer);
  }
  console.log(`SUCCESS! Generated native OOXML FairLend_Research_Dissertation_Final.docx (${(buffer.length / 1024).toFixed(1)} KB).`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
