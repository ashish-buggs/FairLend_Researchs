import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import {
  DatasetSummary,
  LoanRecord,
  ModelId,
  SensitiveAttribute,
  StudentReportMeta,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { ATTRIBUTE_META } from '../ml/dataset';
import { buildEmbeddedFiguresBundle, EmbeddedReportFigures } from './reportFigures';
import {
  ABBREVIATIONS,
  ARCHITECTURE_MODULES,
  BIAS_TAXONOMY_ROWS,
  buildLiveCounterfactualCaseStudies,
  FEATURE_SCHEMA_ROWS,
  HYPERPARAM_ROWS,
  LIST_OF_TABLES,
  LITERATURE_PAPERS,
  REFERENCES_FULL,
  selectStratifiedSampleRows,
  SRS_ROWS,
  TECH_STACK_ROWS,
  TEST_SUITE_ROWS,
  VIVA_QA_FULL,
} from './dissertationContent';

const PAGE_W = 210;
const PAGE_H = 297;
const MARGIN_LEFT = 30; // University of Mumbai 30 mm binding margin
const MARGIN_RIGHT = 20;
const MARGIN_TOP = 24;
const MARGIN_BOTTOM = 24;
const CONTENT_W = PAGE_W - MARGIN_LEFT - MARGIN_RIGHT; // 160 mm

const COLOR_NAVY: [number, number, number] = [30, 58, 138];
const COLOR_DARK: [number, number, number] = [15, 23, 42];
const COLOR_MUTED: [number, number, number] = [71, 85, 105];
const COLOR_LIGHT_BG: [number, number, number] = [248, 250, 252];
const COLOR_BORDER: [number, number, number] = [203, 213, 225];

function sanitizePdfText(input: string): string {
  return input
    .replace(/₹/g, 'Rs. ')
    .replace(/→/g, '->')
    .replace(/←/g, '<-')
    .replace(/↔/g, '<->')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/≠/g, '!=')
    .replace(/≈/g, '~')
    .replace(/×/g, 'x')
    .replace(/÷/g, '/')
    .replace(/±/g, '+/-')
    .replace(/−/g, '-')
    .replace(/–/g, '-')
    .replace(/—/g, '--')
    .replace(/·/g, '|')
    .replace(/•/g, '-')
    .replace(/“|”/g, '"')
    .replace(/‘|’/g, "'")
    .replace(/…/g, '...')
    .replace(/χ²/g, 'Chi-Square')
    .replace(/α/g, 'alpha')
    .replace(/β/g, 'beta')
    .replace(/λ/g, 'lambda')
    .replace(/σ/g, 'sigma')
    .replace(/τ/g, 'tau')
    .replace(/θ/g, 'theta')
    .replace(/μ/g, 'mu')
    .replace(/π/g, 'pi')
    .replace(/Σ/g, 'Sum')
    .replace(/∈/g, 'in')
    .replace(/∉/g, 'not in')
    .replace(/∀/g, 'for all ')
    .replace(/Ŷ/g, 'Y_hat')
    .replace(/ŷ/g, 'y_hat')
    .replace(/²/g, '^2')
    .replace(/³/g, '^3')
    .replace(/₀/g, '_0')
    .replace(/₁/g, '_1')
    .replace(/ᵢ/g, '_i')
    .replace(/[^\x09\x0A\x0D\x20-\x7E\xA0-\xFF]/g, '');
}

function pct(v: number, digits = 1): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function num(v: number, digits = 3): string {
  return v.toFixed(digits);
}

function signed(v: number, digits = 3): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
}

function toRoman(n: number): string {
  const map: [number, string][] = [
    [10, 'x'],
    [9, 'ix'],
    [5, 'v'],
    [4, 'iv'],
    [1, 'i'],
  ];
  let rem = n;
  let out = '';
  for (const [val, sym] of map) {
    while (rem >= val) {
      out += sym;
      rem -= val;
    }
  }
  return out || String(n);
}

interface ImageDimensions {
  width: number;
  height: number;
  format: 'JPEG' | 'PNG';
}

function detectImageFormat(dataUri: string): 'JPEG' | 'PNG' {
  return dataUri.startsWith('data:image/jpeg') || dataUri.startsWith('data:image/jpg')
    ? 'JPEG'
    : 'PNG';
}

async function getImageDimensions(dataUri: string): Promise<ImageDimensions> {
  const format = detectImageFormat(dataUri);
  return await new Promise<ImageDimensions>((resolve) => {
    const img = new Image();
    img.onload = () => {
      resolve({
        width: img.naturalWidth || 800,
        height: img.naturalHeight || 450,
        format,
      });
    };
    img.onerror = () => resolve({ width: 800, height: 450, format });
    img.src = dataUri;
  });
}

class AcademicPdfBuilder {
  doc: jsPDF;
  cursorY: number;
  tocEntries: { section: string; title: string; rawPage: number; isFrontMatter: boolean }[] = [];
  chapterOneRawPage = 0;

  constructor() {
    this.doc = new jsPDF({
      orientation: 'portrait',
      unit: 'mm',
      format: 'a4',
      compress: true,
    });
    this.cursorY = MARGIN_TOP;
  }

  currentPage(): number {
    return this.doc.getNumberOfPages();
  }

  newPage(): void {
    this.doc.addPage('a4', 'portrait');
    this.cursorY = MARGIN_TOP;
  }

  ensureSpace(requiredMm: number): void {
    if (this.cursorY + requiredMm > PAGE_H - MARGIN_BOTTOM) {
      this.newPage();
    }
  }

  recordSection(section: string, title: string, isFrontMatter = false): void {
    const rawPage = this.currentPage();
    if (!isFrontMatter && this.chapterOneRawPage === 0) {
      this.chapterOneRawPage = rawPage;
    }
    this.tocEntries.push({ section, title, rawPage, isFrontMatter });
  }

  addFrontMatterHeading(title: string, recordInToc = true, tocSection = 'Front Matter'): void {
    this.newPage();
    if (recordInToc) {
      this.recordSection(tocSection, title, true);
    }
    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(15);
    this.doc.setTextColor(...COLOR_NAVY);
    this.doc.text(sanitizePdfText(title.toUpperCase()), MARGIN_LEFT + CONTENT_W / 2, this.cursorY, {
      align: 'center',
    });
    this.cursorY += 3;
    this.doc.setDrawColor(...COLOR_NAVY);
    this.doc.setLineWidth(0.5);
    this.doc.line(MARGIN_LEFT, this.cursorY, MARGIN_LEFT + CONTENT_W, this.cursorY);
    this.cursorY += 8;
  }

  addChapterHeading(chapterLabel: string, title: string): void {
    this.newPage();
    this.recordSection(chapterLabel, title, false);

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(10.5);
    this.doc.setTextColor(...COLOR_MUTED);
    this.doc.text(sanitizePdfText(chapterLabel.toUpperCase()), MARGIN_LEFT, this.cursorY);
    this.cursorY += 6;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(16);
    this.doc.setTextColor(...COLOR_NAVY);
    const lines = this.doc.splitTextToSize(sanitizePdfText(title), CONTENT_W);
    this.doc.text(lines, MARGIN_LEFT, this.cursorY);
    this.cursorY += lines.length * 6.5 + 1.5;

    this.doc.setDrawColor(...COLOR_NAVY);
    this.doc.setLineWidth(0.6);
    this.doc.line(MARGIN_LEFT, this.cursorY, MARGIN_LEFT + CONTENT_W, this.cursorY);
    this.cursorY += 7;
  }

  addSubHeading(title: string): void {
    this.ensureSpace(16);
    this.cursorY += 3;
    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(12);
    this.doc.setTextColor(...COLOR_DARK);
    const lines = this.doc.splitTextToSize(sanitizePdfText(title), CONTENT_W);
    this.doc.text(lines, MARGIN_LEFT, this.cursorY);
    this.cursorY += lines.length * 5.2 + 2;
  }

  addParagraph(text: string, options?: { boldPrefix?: string; indent?: number; spaceAfter?: number }): void {
    const indent = options?.indent ?? 0;
    const spaceAfter = options?.spaceAfter ?? 3.6;
    const fullText = options?.boldPrefix ? `${options.boldPrefix} ${text}` : text;
    const clean = sanitizePdfText(fullText);

    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(10.5);
    this.doc.setTextColor(...COLOR_DARK);

    const lines = this.doc.splitTextToSize(clean, CONTENT_W - indent);
    const lineHeight = 4.9;

    for (let i = 0; i < lines.length; i++) {
      this.ensureSpace(lineHeight + 1);
      this.doc.text(lines[i], MARGIN_LEFT + indent, this.cursorY);
      this.cursorY += lineHeight;
    }
    this.cursorY += spaceAfter;
  }

  addBullet(label: string, body: string): void {
    const clean = sanitizePdfText(`- ${label}: ${body}`);
    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(10.2);
    this.doc.setTextColor(...COLOR_DARK);

    const lines = this.doc.splitTextToSize(clean, CONTENT_W - 5);
    const lineHeight = 4.7;
    for (let i = 0; i < lines.length; i++) {
      this.ensureSpace(lineHeight + 1);
      this.doc.text(lines[i], MARGIN_LEFT + 4, this.cursorY);
      this.cursorY += lineHeight;
    }
    this.cursorY += 1.6;
  }

  addFormulaBox(formulaLines: string[]): void {
    const cleanLines = formulaLines.flatMap((line) =>
      this.doc.splitTextToSize(sanitizePdfText(line), CONTENT_W - 12)
    );
    const boxH = cleanLines.length * 4.6 + 7;
    this.ensureSpace(boxH + 4);

    this.doc.setFillColor(...COLOR_LIGHT_BG);
    this.doc.setDrawColor(...COLOR_BORDER);
    this.doc.setLineWidth(0.3);
    this.doc.rect(MARGIN_LEFT, this.cursorY - 2, CONTENT_W, boxH, 'FD');

    this.doc.setDrawColor(...COLOR_NAVY);
    this.doc.setLineWidth(1.0);
    this.doc.line(MARGIN_LEFT, this.cursorY - 2, MARGIN_LEFT, this.cursorY - 2 + boxH);

    this.doc.setFont('courier', 'normal');
    this.doc.setFontSize(8.8);
    this.doc.setTextColor(...COLOR_DARK);
    let y = this.cursorY + 2.5;
    for (const line of cleanLines) {
      this.doc.text(line, MARGIN_LEFT + 5, y);
      y += 4.6;
    }
    this.cursorY += boxH + 3.5;
  }

  addCodeListing(title: string, codeLines: string[]): void {
    const wrapped = codeLines.flatMap((l) =>
      this.doc.splitTextToSize(sanitizePdfText(l), CONTENT_W - 10)
    );
    const needed = 12 + Math.min(wrapped.length, 8) * 4.1;
    this.ensureSpace(needed);

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(9.5);
    this.doc.setTextColor(...COLOR_NAVY);
    this.doc.text(sanitizePdfText(title), MARGIN_LEFT, this.cursorY);
    this.cursorY += 4.5;

    this.doc.setFont('courier', 'normal');
    this.doc.setFontSize(8.1);
    this.doc.setTextColor(...COLOR_DARK);

    let idx = 0;
    while (idx < wrapped.length) {
      const available = PAGE_H - MARGIN_BOTTOM - this.cursorY - 4;
      const linesFit = Math.max(1, Math.floor(available / 4.0));
      const chunk = wrapped.slice(idx, idx + linesFit);
      const blockH = chunk.length * 4.0 + 4;

      this.doc.setFillColor(...COLOR_LIGHT_BG);
      this.doc.setDrawColor(...COLOR_BORDER);
      this.doc.setLineWidth(0.25);
      this.doc.rect(MARGIN_LEFT, this.cursorY - 1.5, CONTENT_W, blockH, 'FD');

      let y = this.cursorY + 2;
      for (const line of chunk) {
        this.doc.text(line, MARGIN_LEFT + 4, y);
        y += 4.0;
      }
      this.cursorY += blockH + 2.5;
      idx += chunk.length;
      if (idx < wrapped.length) {
        this.newPage();
      }
    }
    this.cursorY += 2;
  }

  addTable(
    caption: string,
    head: string[],
    body: string[][],
    options?: { fontSize?: number; columnStyles?: Record<number, { cellWidth?: number; halign?: 'left' | 'center' | 'right' }> }
  ): void {
    this.ensureSpace(24);
    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(9.5);
    this.doc.setTextColor(...COLOR_DARK);
    const capLines = this.doc.splitTextToSize(sanitizePdfText(caption), CONTENT_W);
    this.doc.text(capLines, MARGIN_LEFT, this.cursorY);
    this.cursorY += capLines.length * 4.2 + 1.5;

    autoTable(this.doc, {
      startY: this.cursorY,
      margin: { left: MARGIN_LEFT, right: MARGIN_RIGHT, top: MARGIN_TOP, bottom: MARGIN_BOTTOM },
      head: [head.map((h) => sanitizePdfText(h))],
      body: body.map((row) => row.map((cell) => sanitizePdfText(cell))),
      theme: 'grid',
      styles: {
        font: 'times',
        fontSize: options?.fontSize ?? 8.4,
        cellPadding: 2.0,
        textColor: COLOR_DARK,
        lineColor: COLOR_BORDER,
        lineWidth: 0.2,
        overflow: 'linebreak',
      },
      headStyles: {
        fillColor: COLOR_NAVY,
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        halign: 'left',
      },
      alternateRowStyles: {
        fillColor: COLOR_LIGHT_BG,
      },
      columnStyles: options?.columnStyles,
    });

    const lastAutoTable = (this.doc as unknown as { lastAutoTable?: { finalY: number } }).lastAutoTable;
    this.cursorY = (lastAutoTable?.finalY ?? this.cursorY + 20) + 6;
  }

  async addFigure(
    dataUri: string | null,
    caption: string,
    maxHeightMm = 78
  ): Promise<void> {
    if (!dataUri) return;
    const dims = await getImageDimensions(dataUri);
    const aspect = dims.width / dims.height;

    let drawW = CONTENT_W - 6;
    let drawH = drawW / aspect;
    if (drawH > maxHeightMm) {
      drawH = maxHeightMm;
      drawW = drawH * aspect;
    }

    const capLines = this.doc.splitTextToSize(sanitizePdfText(caption), CONTENT_W - 8);
    const totalNeeded = drawH + capLines.length * 4.2 + 12;
    this.ensureSpace(totalNeeded);

    const frameX = MARGIN_LEFT;
    const frameY = this.cursorY;
    const imgX = MARGIN_LEFT + (CONTENT_W - drawW) / 2;
    const imgY = frameY + 3;

    this.doc.setFillColor(255, 255, 255);
    this.doc.setDrawColor(...COLOR_BORDER);
    this.doc.setLineWidth(0.3);
    this.doc.rect(frameX, frameY, CONTENT_W, drawH + capLines.length * 4.2 + 9, 'FD');

    try {
      this.doc.addImage(dataUri, dims.format, imgX, imgY, drawW, drawH, undefined, 'FAST');
    } catch {
      // Skip image rendering gracefully if image encoding fails
    }

    this.doc.setFont('times', 'italic');
    this.doc.setFontSize(8.8);
    this.doc.setTextColor(...COLOR_MUTED);
    this.doc.text(capLines, MARGIN_LEFT + CONTENT_W / 2, imgY + drawH + 4.8, { align: 'center' });

    this.cursorY = frameY + drawH + capLines.length * 4.2 + 14;
  }

  renderCoverPage(meta: StudentReportMeta): void {
    // Formal University of Mumbai double-border cover page
    this.doc.setDrawColor(...COLOR_NAVY);
    this.doc.setLineWidth(0.9);
    this.doc.rect(16, 14, PAGE_W - 32, PAGE_H - 28);
    this.doc.setLineWidth(0.3);
    this.doc.rect(18.5, 16.5, PAGE_W - 37, PAGE_H - 33);

    const centerX = PAGE_W / 2;
    let y = 38;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(12);
    this.doc.setTextColor(...COLOR_MUTED);
    this.doc.text('A RESEARCH PROJECT DISSERTATION ON', centerX, y, { align: 'center' });
    y += 12;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(19);
    this.doc.setTextColor(...COLOR_NAVY);
    const titleLines = this.doc.splitTextToSize(sanitizePdfText(meta.projectTitle.toUpperCase()), 152);
    this.doc.text(titleLines, centerX, y, { align: 'center' });
    y += titleLines.length * 8.5 + 8;

    this.doc.setDrawColor(...COLOR_NAVY);
    this.doc.setLineWidth(0.6);
    this.doc.line(58, y, PAGE_W - 58, y);
    y += 14;

    this.doc.setFont('times', 'italic');
    this.doc.setFontSize(11.5);
    this.doc.setTextColor(...COLOR_DARK);
    this.doc.text('Submitted in partial fulfillment of the requirements for the degree of', centerX, y, {
      align: 'center',
    });
    y += 10;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(14);
    this.doc.setTextColor(...COLOR_DARK);
    this.doc.text('MASTER OF SCIENCE IN INFORMATION TECHNOLOGY', centerX, y, { align: 'center' });
    y += 7;
    this.doc.setFontSize(12);
    this.doc.text('(M.Sc. IT - Semester III : Research Project)', centerX, y, { align: 'center' });
    y += 20;

    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(11);
    this.doc.text('Submitted By', centerX, y, { align: 'center' });
    y += 8;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(14);
    this.doc.setTextColor(...COLOR_NAVY);
    this.doc.text(sanitizePdfText(meta.studentName), centerX, y, { align: 'center' });
    y += 7;

    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(11);
    this.doc.setTextColor(...COLOR_DARK);
    this.doc.text(sanitizePdfText(`Seat / Roll Number: ${meta.seatNumber}`), centerX, y, {
      align: 'center',
    });
    y += 18;

    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(11);
    this.doc.text('Under the Guidance of', centerX, y, { align: 'center' });
    y += 8;

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(13);
    this.doc.text(sanitizePdfText(meta.guideName), centerX, y, { align: 'center' });
    y += 24;

    // Bottom institutional block
    this.doc.setDrawColor(...COLOR_BORDER);
    this.doc.setLineWidth(0.4);
    this.doc.line(42, 224, PAGE_W - 42, 224);

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(12);
    this.doc.setTextColor(...COLOR_DARK);
    const collegeLines = this.doc.splitTextToSize(sanitizePdfText(meta.collegeName), 150);
    this.doc.text(collegeLines, centerX, 234, { align: 'center' });

    this.doc.setFont('times', 'bold');
    this.doc.setFontSize(14);
    this.doc.setTextColor(...COLOR_NAVY);
    this.doc.text('UNIVERSITY OF MUMBAI', centerX, 252, { align: 'center' });

    this.doc.setFont('times', 'normal');
    this.doc.setFontSize(11);
    this.doc.setTextColor(...COLOR_MUTED);
    this.doc.text(
      sanitizePdfText(`Academic Year: ${meta.academicYear}   |   ${meta.submissionDate}`),
      centerX,
      263,
      { align: 'center' }
    );
  }

  stampHeadersAndFooters(meta: StudentReportMeta): void {
    const totalPages = this.doc.getNumberOfPages();
    const ch1Start = this.chapterOneRawPage > 0 ? this.chapterOneRawPage : 9;

    for (let p = 2; p <= totalPages; p++) {
      this.doc.setPage(p);

      // Running header
      this.doc.setFont('times', 'italic');
      this.doc.setFontSize(8.2);
      this.doc.setTextColor(...COLOR_MUTED);
      const shortHeader = sanitizePdfText(
        `${meta.projectTitle.slice(0, 62)}${meta.projectTitle.length > 62 ? '...' : ''}`
      );
      this.doc.text(shortHeader, MARGIN_LEFT, 13);
      this.doc.text('M.Sc. IT Sem III | University of Mumbai', MARGIN_LEFT + CONTENT_W, 13, {
        align: 'right',
      });
      this.doc.setDrawColor(...COLOR_BORDER);
      this.doc.setLineWidth(0.25);
      this.doc.line(MARGIN_LEFT, 15.2, MARGIN_LEFT + CONTENT_W, 15.2);

      // Running footer with Roman numerals for front matter and Arabic for Chapters
      this.doc.setDrawColor(...COLOR_BORDER);
      this.doc.line(MARGIN_LEFT, PAGE_H - 16, MARGIN_LEFT + CONTENT_W, PAGE_H - 16);

      this.doc.setFont('times', 'normal');
      this.doc.setFontSize(8.5);
      this.doc.setTextColor(...COLOR_MUTED);
      this.doc.text(sanitizePdfText(meta.studentName), MARGIN_LEFT, PAGE_H - 11.5);

      const pageLabel =
        p < ch1Start
          ? `Page ${toRoman(p)}`
          : `Page ${p - ch1Start + 1}`;
      this.doc.text(pageLabel, MARGIN_LEFT + CONTENT_W, PAGE_H - 11.5, { align: 'right' });
    }
  }
}

export async function generateResearchReportPdfDoc(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  records: LoanRecord[],
  options?: { includeViva?: boolean }
): Promise<jsPDF> {
  const includeViva = options?.includeViva ?? true;
  const figures: EmbeddedReportFigures = await buildEmbeddedFiguresBundle(experiment, activeAttribute);

  const modelIds: ModelId[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const allAttrs: SensitiveAttribute[] = ['gender', 'propertyArea', 'maritalStatus', 'ageGroup'];
  const activeAttrMeta = ATTRIBUTE_META[activeAttribute];
  const baseAudit = experiment.auditsByAttributeBaseline[activeAttribute];
  const mitAudit = experiment.auditsByAttributeMitigated[activeAttribute];
  const cm = experiment.activeBaselineEval.confusionMatrix;
  const caseStudies = buildLiveCounterfactualCaseStudies(experiment, activeAttribute);
  const samplePool = records.length > 0 ? records : experiment.activeBaselineEval.testPredictions.map((p) => p.record);
  const sampleRows = selectStratifiedSampleRows(samplePool, 12);

  const b = new AcademicPdfBuilder();

  // =========================================================================
  // PAGE i: COVER PAGE
  // =========================================================================
  b.renderCoverPage(meta);

  // =========================================================================
  // PAGE ii: INSTITUTIONAL CERTIFICATE
  // =========================================================================
  b.addFrontMatterHeading('Certificate');
  b.addParagraph(
    `This is to certify that the Research Project Dissertation titled "${meta.projectTitle}" is a bonafide record of original research work carried out by ${meta.studentName} (Seat / Roll Number: ${meta.seatNumber}), a student of Master of Science in Information Technology (M.Sc. IT - Semester III), at ${meta.collegeName}, affiliated to the University of Mumbai, during the academic year ${meta.academicYear}.`
  );
  b.addParagraph(
    `The candidate has completed the design, mathematical formulation, empirical evaluation, algorithmic fairness auditing, and web-based software implementation of the FairLend Research Studio under my continuous supervision. The dissertation satisfies the academic standards and partial fulfillment requirements prescribed by the University of Mumbai for the M.Sc. IT Semester III Research Project course.`
  );
  b.cursorY += 26;

  // Signature grid
  b.doc.setFont('times', 'bold');
  b.doc.setFontSize(10);
  b.doc.setTextColor(...COLOR_DARK);
  const sigY = b.cursorY;
  b.doc.line(MARGIN_LEFT, sigY, MARGIN_LEFT + 46, sigY);
  b.doc.line(MARGIN_LEFT + 57, sigY, MARGIN_LEFT + 103, sigY);
  b.doc.line(MARGIN_LEFT + 114, sigY, MARGIN_LEFT + 160, sigY);

  b.doc.text(sanitizePdfText(meta.guideName), MARGIN_LEFT, sigY + 5);
  b.doc.text(sanitizePdfText(meta.hodName), MARGIN_LEFT + 57, sigY + 5);
  b.doc.text('External Examiner', MARGIN_LEFT + 114, sigY + 5);

  b.doc.setFont('times', 'normal');
  b.doc.setFontSize(9);
  b.doc.setTextColor(...COLOR_MUTED);
  b.doc.text('Project Guide', MARGIN_LEFT, sigY + 10);
  b.doc.text('Head of Department (IT)', MARGIN_LEFT + 57, sigY + 10);
  b.doc.text('University of Mumbai', MARGIN_LEFT + 114, sigY + 10);

  b.cursorY = sigY + 28;
  b.doc.setFont('times', 'normal');
  b.doc.setFontSize(10);
  b.doc.setTextColor(...COLOR_DARK);
  b.doc.text(sanitizePdfText(`Date: ${meta.submissionDate}`), MARGIN_LEFT, b.cursorY);
  b.doc.text('Place: Mumbai, Maharashtra', MARGIN_LEFT + CONTENT_W, b.cursorY, { align: 'right' });

  // =========================================================================
  // PAGE iii: STUDENT DECLARATION & ANTI-PLAGIARISM UNDERTAKING
  // =========================================================================
  b.addFrontMatterHeading('Student Declaration & Anti-Plagiarism Undertaking');
  b.addParagraph(
    `I, ${meta.studentName}, bearing University of Mumbai Seat / Roll Number ${meta.seatNumber}, hereby solemnly declare that the Research Project Dissertation entitled "${meta.projectTitle}" submitted in partial fulfillment of the degree of Master of Science in Information Technology (Semester III) is an authentic, original piece of academic research performed independently by me under the guidance of ${meta.guideName}.`
  );
  b.addParagraph(
    `I further affirm that all theoretical citations, regulatory references (including Reserve Bank of India FREE-AI guidelines and EEOC Four-Fifths compliance thresholds), mathematical formulations, and benchmark references have been duly attributed in the Bibliography. No portion of this dissertation or its accompanying FairLend Research Studio codebase has been previously submitted to any other university or institution for the award of any degree or diploma.`
  );
  b.addParagraph(
    `All experimental results reported in Chapter 6—including classifier ROC-AUC benchmarks, Chi-Square statistical significance tests, Kamiran-Calders sample reweighing outcomes, post-processing threshold sweeps, and individual counterfactual sensitivity audits—are deterministically reproducible directly within the accompanying web application.`
  );
  b.cursorY += 28;
  b.doc.setDrawColor(...COLOR_DARK);
  b.doc.setLineWidth(0.35);
  b.doc.line(MARGIN_LEFT + 100, b.cursorY, MARGIN_LEFT + CONTENT_W, b.cursorY);
  b.doc.setFont('times', 'bold');
  b.doc.setFontSize(10.5);
  b.doc.setTextColor(...COLOR_DARK);
  b.doc.text(sanitizePdfText(meta.studentName), MARGIN_LEFT + 100, b.cursorY + 5);
  b.doc.setFont('times', 'normal');
  b.doc.setFontSize(9.5);
  b.doc.setTextColor(...COLOR_MUTED);
  b.doc.text(sanitizePdfText(`Seat No: ${meta.seatNumber}`), MARGIN_LEFT + 100, b.cursorY + 10);
  b.doc.text(sanitizePdfText(`Date: ${meta.submissionDate}`), MARGIN_LEFT, b.cursorY + 5);

  // =========================================================================
  // PAGE iv: ACKNOWLEDGEMENT
  // =========================================================================
  b.addFrontMatterHeading('Acknowledgement');
  b.addParagraph(
    `The successful completion of this M.Sc. IT Semester III Research Project dissertation would not have been possible without the academic mentorship, institutional infrastructure, and constructive guidance of several individuals whom I wish to thank sincerely.`
  );
  b.addParagraph(
    `First and foremost, I express my profound gratitude to my Project Guide, ${meta.guideName}, for their continuous intellectual encouragement, critical methodological feedback on fairness-accuracy trade-offs, and steadfast oversight throughout every phase of system architecture, experimental validation, and dissertation drafting.`
  );
  b.addParagraph(
    `I am deeply indebted to ${meta.hodName}, Head of the Department of Information Technology at ${meta.collegeName}, for fostering an inspiring research environment and providing academic facilities aligned with the University of Mumbai postgraduate curriculum.`
  );
  b.addParagraph(
    `I also extend my appreciation to the faculty members of the Department of Information Technology, fellow postgraduate peers for thoughtful peer-review discussions on algorithmic accountability in Indian financial services, and my family for their unwavering encouragement throughout the semester.`
  );

  // =========================================================================
  // PAGE v: ABSTRACT & KEYWORDS
  // =========================================================================
  b.addFrontMatterHeading('Abstract');
  b.addParagraph(
    `Automated credit underwriting powered by supervised machine learning enables commercial banks and non-banking financial companies (NBFCs) to process retail loan applications with high throughput and consistent risk calibration. Nevertheless, predictive models trained on historical lending portfolios frequently internalize, codify, and amplify structural demographic disparities across legally or ethically sensitive attributes such as Gender, Property Area, Marital Status, and Age Cohort—even when explicit demographic identifiers are removed prior to model fitting.`
  );
  b.addParagraph(
    `This dissertation presents the design, mathematical formalization, software implementation, and empirical evaluation of FairLend Research Studio—an end-to-end Loan Approval Prediction and Algorithmic Bias Analysis workbench evaluated on ${summary.totalRecords} retail credit records (${summary.trainCount} training, ${summary.testCount} stratified hold-out test; baseline approval rate ${pct(summary.overallApprovalRate)}, mean applicant income Rs. ${Math.round(summary.avgApplicantIncome).toLocaleString('en-IN')}/month, mean CIBIL score ${Math.round(summary.avgCibilScore)}). Three supervised classifiers—L2-Regularized Logistic Regression, Gini-Weighted CART Decision Tree, and a 21-Tree Bagged Random Forest Ensemble—are benchmarked across Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, and Log-Loss.`
  );
  b.addParagraph(
    `Each model is audited across four protected attributes using five formal fairness metrics (Disparate Impact Ratio, Statistical Parity Difference, Equal Opportunity Difference, Average Odds Difference, and Predictive Parity Difference) coupled with 1-df Pearson Chi-Square independence testing. On the active baseline classifier (${experiment.activeBaselineEval.modelName}), auditing ${activeAttrMeta.label} exposes a Disparate Impact ratio of ${num(baseAudit.disparateImpact)} (Statistical Parity Difference = ${signed(baseAudit.statisticalParityDiff)}, Equal Opportunity Difference = ${signed(baseAudit.equalOpportunityDiff)}, Chi-Square p = ${baseAudit.pValue < 0.001 ? '< 0.001' : num(baseAudit.pValue)}), confirming statistically measurable disparity relative to the EEOC Four-Fifths (0.80) benchmark.`
  );
  b.addParagraph(
    `To resolve this disparity rigorously without data leakage, the framework benchmarks three mitigation paradigms: Fairness Through Unawareness, Pre-Processing Kamiran-Calders Sample Reweighing, and Zero-Leakage Post-Processing Group Threshold Optimization. Applying the active mitigation pipeline improves Disparate Impact to ${num(mitAudit.disparateImpact)} (SPD = ${signed(mitAudit.statisticalParityDiff)}, EOD = ${signed(mitAudit.equalOpportunityDiff)}) while preserving test accuracy at ${pct(experiment.activeMitigatedEval.accuracy)} (baseline: ${pct(experiment.activeBaselineEval.accuracy)}). Furthermore, local feature attribution and counterfactual attribute-flip sensitivity testing confirm individual-level decision invariance, providing an auditable governance blueprint aligned with the Reserve Bank of India (RBI) FREE-AI framework.`
  );
  b.addFormulaBox([
    'Keywords: Algorithmic Fairness, Loan Approval Prediction, Credit Risk Modeling, Disparate Impact,',
    'Kamiran-Calders Reweighing, Equalized Odds, Post-Processing Threshold Optimization,',
    'Counterfactual Explainability, Responsible AI, RBI FREE-AI Governance.',
  ]);

  // =========================================================================
  // RESERVE TOC PAGE (populated after all chapters finish for exact page numbers)
  // =========================================================================
  b.newPage();
  const tocPageNumber = b.currentPage();
  b.recordSection('Front Matter', 'Table of Contents', true);

  // =========================================================================
  // LIST OF TABLES, LIST OF FIGURES & ABBREVIATIONS
  // =========================================================================
  b.addFrontMatterHeading('List of Tables');
  b.addTable(
    'Summary of Formal Empirical, Architectural, and Taxonomic Tables',
    ['Table No.', 'Table Title', 'Location'],
    LIST_OF_TABLES.map((t) => [t.no, t.title, t.chapter]),
    {
      fontSize: 8.5,
      columnStyles: { 0: { cellWidth: 22 }, 2: { cellWidth: 26 } },
    }
  );

  b.addFrontMatterHeading('List of Figures & Abbreviations');
  b.addTable(
    'Visual Illustrations, System Diagrams, and Empirical Plots Embedded in This Dissertation',
    ['Figure No.', 'Figure Caption', 'Chapter'],
    [
      ['Figure 1.1', 'Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness', 'Chapter 1'],
      ['Figure 3.1', 'FairLend Five-Stage End-to-End Machine Learning & Fairness Audit Architecture', 'Chapter 3'],
      ['Figure 3.2', 'Pre-Processing and Post-Processing Fairness Calibration Lifecycle', 'Chapter 3'],
      ['Figure 6.1', 'Receiver Operating Characteristic (ROC) Curve Comparison Across Supervised Classifiers', 'Chapter 6'],
      ['Figure 6.2', 'Normalized Predictive and Protected Feature Importance Ranking', 'Chapter 6'],
      ['Figure 6.3', `Subgroup Approval Rate Disparity Analysis (${activeAttrMeta.label}: Baseline vs. Mitigated)`, 'Chapter 6'],
      ['Figure 6.4', 'Empirical Accuracy-Fairness Pareto Trade-Off Curve Across Threshold Shifts', 'Chapter 6'],
      ['Figure 6.5', 'Counterfactual Fairness Invariance Paradigm Across Protected Demographic Flips', 'Chapter 6'],
    ],
    {
      fontSize: 8.3,
      columnStyles: { 0: { cellWidth: 24 }, 2: { cellWidth: 22 } },
    }
  );

  b.addTable(
    'List of Technical Abbreviations and Acronyms',
    ['Abbreviation', 'Full Technical Expansion'],
    ABBREVIATIONS.map((a) => [a.term, a.meaning]),
    {
      fontSize: 8.3,
      columnStyles: { 0: { cellWidth: 32 } },
    }
  );

  // =========================================================================
  // CHAPTER 1: INTRODUCTION
  // =========================================================================
  b.addChapterHeading('Chapter 1', 'Introduction');

  b.addSubHeading('1.1 Background and Context of Automated Credit Underwriting');
  b.addParagraph(
    `Access to formal retail credit—spanning housing loans, education financing, micro-enterprise working capital, and personal loans—is a foundational pillar of household wealth accumulation and socioeconomic mobility. Over the past decade, commercial banks, housing finance companies, and FinTech lenders in India have transitioned from manual rule-based branch underwriting toward data-driven machine learning (ML) credit decision engines. By ingesting applicant income, CIBIL credit bureau scores, debt-to-income (DTI) ratios, loan tenor, collateral area, and employment stability, modern classifiers score thousands of applications per second with markedly higher discriminatory power (ROC-AUC) than legacy scorecards.`
  );
  b.addParagraph(
    `However, the widespread deployment of algorithmic credit scoring introduces a subtle socio-technical hazard: supervised models optimize empirical risk minimization over historical loan labels that were themselves shaped by decades of human underwriting heuristics, unequal financial inclusion, and geographic redlining. Consequently, an algorithm that achieves strong aggregate accuracy can simultaneously reject creditworthy female, rural, unmarried, or older applicants at systematically higher rates than financially identical peers from historically favored segments.`
  );

  await b.addFigure(
    figures.coverFairness,
    'Figure 1.1: Conceptual Equilibrium Between Credit Risk Discrimination and Algorithmic Fairness in Retail Lending.'
  );

  b.addSubHeading('1.2 Regulatory Landscape: RBI FREE-AI & Global Fair Lending Standards');
  b.addParagraph(
    `Fair lending governance has rapidly evolved from an abstract academic concern into an explicit regulatory compliance mandate. In the United States, the Equal Credit Opportunity Act (ECOA) and Fair Housing Act prohibit both disparate treatment and disparate impact, operationalized quantitatively through the EEOC Four-Fifths (80%) adverse impact rule (Disparate Impact Ratio >= 0.80). In Europe, the EU Artificial Intelligence Act explicitly classifies creditworthiness assessment and credit scoring algorithms as "High-Risk AI Systems" requiring continuous bias monitoring, technical documentation, and human oversight.`
  );
  b.addParagraph(
    `In India, the Reserve Bank of India (RBI) Digital Lending Directions and the RBI Committee Report on Framework for Responsible and Ethical Enablement of Artificial Intelligence (FREE-AI) emphasize seven foundational sutras—including Trust, People-First Fairness, Accountability, and Understandability—requiring regulated financial entities to audit models for proxy discrimination, maintain reproducible validation evidence, and offer transparent adverse-action explanations to declined borrowers.`
  );

  b.addSubHeading('1.3 Problem Statement & Research Questions');
  b.addParagraph(
    `Despite growing regulatory clarity, most entry-level machine learning loan prediction prototypes evaluate models solely on aggregate accuracy and confusion matrices while ignoring group error asymmetries, statistical significance of demographic disparities, proxy variable leakage, and post-mitigation accuracy costs. This study addresses four formal research questions:`
  );
  b.addBullet('RQ1 (Predictive Performance)', 'How do interpretable linear classifiers (L2 Logistic Regression), single-tree models (CART), and bagged tree ensembles (Random Forest) compare on Indian retail loan approval prediction across ROC-AUC, F1-Score, Specificity, and Log-Loss?');
  b.addBullet('RQ2 (Disparity Detection)', 'To what extent do baseline credit classifiers exhibit statistically significant Disparate Impact (DI < 0.80), Statistical Parity gaps, and Equal Opportunity disparities across Gender, Property Area, Marital Status, and Age Group?');
  b.addBullet('RQ3 (Mitigation Efficacy)', 'Why does naive "Fairness Through Unawareness" fail under correlated proxy features, and how effectively do Kamiran-Calders Sample Reweighing and Zero-Leakage Post-Processing Threshold Optimization restore compliance?');
  b.addBullet('RQ4 (Individual Accountability)', 'Can real-time local feature attribution and counterfactual protected-attribute flip auditing expose individual decision fragility for borderline retail borrowers?');

  b.addSubHeading('1.4 Research Objectives & Dissertation Organization');
  b.addParagraph(
    `The core objectives of this M.Sc. IT research project are: (1) construct a reproducible, deterministic Indian retail loan dataset generator alongside custom CSV ingestion; (2) implement three transparent from-scratch supervised ML models in TypeScript; (3) architect an interactive multi-attribute fairness auditing engine computing five quantitative metrics plus Pearson Chi-Square p-values; (4) benchmark pre-processing and post-processing bias mitigation strategies along an explicit Pareto Accuracy-Fairness curve; and (5) deliver a complete academic reporting and Google Drive cloud repository workbench.`
  );
  b.addParagraph(
    `The remainder of this dissertation is organized as follows: Chapter 2 reviews twelve foundational research papers and algorithmic bias taxonomies; Chapter 3 presents the CRISP-DM methodology and exact mathematical formulations; Chapter 4 specifies system requirements and architecture; Chapter 5 details implementation, hyperparameters, and core pseudocode; Chapter 6 presents full empirical results and live counterfactual case studies; Chapter 7 documents verification testing and governance; and Chapter 8 concludes with limitations and future research directions.`
  );

  // =========================================================================
  // CHAPTER 2: LITERATURE REVIEW & THEORETICAL FOUNDATIONS
  // =========================================================================
  b.addChapterHeading('Chapter 2', 'Literature Review & Theoretical Foundations');

  b.addSubHeading('2.1 Taxonomy of Algorithmic Bias in Retail Credit Scoring');
  b.addParagraph(
    `Algorithmic unfairness in financial decision systems rarely originates from a single malicious rule. Drawing upon Suresh and Guttag (2021) and Mehrabi et al. (2021), bias enters the credit machine learning lifecycle across seven distinct technical stages, summarized in Table 2.1.`
  );

  b.addTable(
    'Table 2.1: Taxonomy of Algorithmic Bias Sources in Retail Credit Scoring',
    ['Bias Category', 'Pipeline Stage', 'Underlying Mechanism', 'Retail Credit Example'],
    BIAS_TAXONOMY_ROWS.map((r) => [r.type, r.stage, r.mechanism, r.creditExample]),
    { fontSize: 8.1, columnStyles: { 0: { cellWidth: 28 }, 1: { cellWidth: 24 } } }
  );

  b.addSubHeading('2.2 Synthesis of Twelve Foundational Research Studies');
  b.addParagraph(
    `To ground our algorithmic design in peer-reviewed scholarship, twelve landmark studies spanning statistical fairness definitions, bias mitigation optimization, impossibility theorems, credit scoring benchmarks, and explainable AI (XAI) were systematically reviewed and synthesized in Table 2.2.`
  );

  b.addTable(
    'Table 2.2: Comparative Literature Synthesis of Twelve Foundational Fairness & Credit Studies',
    ['Authors', 'Year', 'Research Focus', 'Key Methodological Findings'],
    LITERATURE_PAPERS.map((p) => [p.authors, p.year, p.focus, p.findings]),
    { fontSize: 7.9, columnStyles: { 0: { cellWidth: 32 }, 1: { cellWidth: 12, halign: 'center' }, 2: { cellWidth: 36 } } }
  );

  b.addSubHeading('2.3 Fairness Impossibility Theorems & Identified Research Gap');
  b.addParagraph(
    `A pivotal theoretical constraint discovered independently by Kleinberg et al. (2017) and Chouldechova (2017) is that three intuitive fairness notions—Calibration Within Groups, Equal False Positive Rates, and Equal False Negative Rates—cannot be simultaneously satisfied whenever demographic subgroups possess unequal historical base approval rates (unless the classifier is 100% perfect). Consequently, fair credit engineering is not a binary pass/fail checkbox but a principled multi-objective trade-off between Demographic Parity (DI/SPD), Equal Opportunity (EOD), and Calibration (PPD).`
  );
  b.addParagraph(
    `Identified Research Gap: Existing academic notebooks typically run static Python scripts on a single dataset snapshot without allowing credit risk reviewers to interactively inspect proxy correlations, test zero-leakage post-processing threshold shifts, execute individual counterfactual flips, or export synchronized compliance documentation. FairLend Research Studio directly bridges this operational gap.`
  );

  // =========================================================================
  // CHAPTER 3: RESEARCH METHODOLOGY & MATHEMATICAL FORMULATIONS
  // =========================================================================
  b.addChapterHeading('Chapter 3', 'Research Methodology & Mathematical Formulations');

  b.addSubHeading('3.1 CRISP-DM Experimental Lifecycle');
  b.addParagraph(
    `This study adopts an enhanced Cross-Industry Standard Process for Data Mining (CRISP-DM) methodology augmented with dedicated Fairness Auditing and Mitigation Verification stages. All random operations—dataset synthesis, 80:20 stratified train-test splitting, and Random Forest bootstrap resampling—are controlled via a deterministic Mulberry32 pseudo-random number generator (PRNG) so every empirical table and chart is 100% bit-reproducible across browser runs.`
  );

  await b.addFigure(
    figures.architectureDiagram,
    'Figure 3.1: FairLend Five-Stage End-to-End Machine Learning and Algorithmic Bias Audit Pipeline.',
    46
  );

  b.addSubHeading('3.2 Dataset Schema & Exploratory Subgroup Distribution');
  b.addParagraph(
    `The active benchmark corpus (${summary.sourceLabel}) comprises ${summary.totalRecords} retail loan applications partitioned via stratified 80:20 splitting into ${summary.trainCount} training records and ${summary.testCount} unseen evaluation records. Each record spans 16 attributes encompassing financial creditworthiness predictors, engineered debt-to-income ratios, four protected demographic dimensions, and the binary approval target (Table 3.1).`
  );

  b.addTable(
    'Table 3.1: Loan Dataset 16-Attribute Schema, Data Types, Preprocessing & Sensitivity Classification',
    ['Attribute', 'Type / Domain', 'Transformation', 'Role / Sensitivity'],
    FEATURE_SCHEMA_ROWS.map((r) => [r.col, `${r.type} (${r.domain})`, r.transform, r.role]),
    { fontSize: 7.9, columnStyles: { 0: { cellWidth: 28 }, 1: { cellWidth: 38 } } }
  );

  b.addTable(
    'Table 3.2: Exploratory Demographic Subgroup Representation and Base-Rate Approval Distribution',
    ['Protected Attribute', 'Subgroup', 'Records (n)', 'Portfolio Share', 'Empirical Approval Rate'],
    allAttrs.flatMap((attr) => {
      const stats = summary.byAttribute[attr];
      return stats.map((s) => [
        ATTRIBUTE_META[attr].label,
        s.group,
        String(s.count),
        pct(s.share),
        pct(s.approvalRate),
      ]);
    }),
    { fontSize: 8.2, columnStyles: { 2: { halign: 'right' }, 3: { halign: 'right' }, 4: { halign: 'right' } } }
  );

  b.addSubHeading('3.3 Supervised Classification Algorithms');
  b.addParagraph(
    `To evaluate whether non-linear tree ensembles exacerbate or attenuate demographic disparity compared to linear risk scorecards, three classifiers were implemented natively with sample-weight support (enabling seamless Kamiran-Calders pre-processing):`
  );
  b.addFormulaBox([
    '1. Sample-Weighted L2 Logistic Regression:',
    '   P(Y = 1 | x) = sigma(w^T x + b) = 1 / (1 + exp(-(w^T x + b)))',
    '   L(w, b) = -(1/N) * Sum_i [ omega_i * (y_i*log(p_i) + (1-y_i)*log(1-p_i)) ] + (lambda/2)*||w||^2',
    '',
    '2. Weighted CART Decision Tree (Gini Impurity):',
    '   Gini(S) = 1 - [ (W_pos / W_tot)^2 + (W_neg / W_tot)^2 ],   maxDepth = 5, minSamplesLeaf = 8',
    '',
    '3. Bagged Random Forest Ensemble (B = 21 trees, feature subsampling m = floor(sqrt(p)) + 1):',
    '   P_RF(Y = 1 | x) = (1 / B) * Sum_{b=1..B} P_b(Y = 1 | x)',
  ]);

  b.addSubHeading('3.4 Quantitative Algorithmic Fairness Metrics & Significance Testing');
  b.addParagraph(
    `Let A in {priv, unpriv} denote a binary partition of a protected attribute, Y in {0, 1} the ground-truth loan outcome, and Y_hat in {0, 1} the classifier prediction. Five complementary fairness criteria and a statistical independence test are formally computed:`
  );
  b.addFormulaBox([
    'Disparate Impact Ratio (DI):            DI  = P(Y_hat=1 | A=unpriv) / P(Y_hat=1 | A=priv)   [Target >= 0.80]',
    'Statistical Parity Difference (SPD):    SPD = P(Y_hat=1 | A=unpriv) - P(Y_hat=1 | A=priv)   [Ideal = 0.000]',
    'Equal Opportunity Difference (EOD):     EOD = TPR(A=unpriv) - TPR(A=priv)                   [Ideal = 0.000]',
    'Average Odds Difference (AOD):          AOD = 0.5 * [ (FPR_u - FPR_p) + (TPR_u - TPR_p) ]   [Ideal = 0.000]',
    'Predictive Parity Difference (PPD):     PPD = PPV(A=unpriv) - PPV(A=priv)                   [Ideal = 0.000]',
    'Pearson Chi-Square (1 df):              Chi2 = Sum [ (O_ij - E_ij)^2 / E_ij ],  p = erfc(sqrt(Chi2 / 2))',
  ]);

  b.addSubHeading('3.5 Bias Mitigation Formulations (Pre-Processing vs. Post-Processing)');
  b.addParagraph(
    `Three mitigation interventions are benchmarked rigorously against the baseline classifier: (a) Fairness Through Unawareness (dropping the protected attribute vector during training to expose residual proxy leakage); (b) Kamiran-Calders (2012) Pre-Processing Sample Reweighing, which assigns exact inverse-propensity training weights omega(a, y) = [P(A=a) * P(Y=y)] / P(A=a, Y=y) so protected status and loan label become statistically independent prior to optimization; and (c) Zero-Leakage Post-Processing Group Threshold Optimization, which solves for group-specific decision cutoffs (tau_priv, tau_unpriv) strictly on training-set scores before evaluating on unseen hold-out records.`
  );

  await b.addFigure(
    figures.biasPipeline,
    'Figure 3.2: Pre-Processing Sample Reweighing and Post-Processing Threshold Calibration Lifecycle.'
  );

  // =========================================================================
  // CHAPTER 4: SYSTEM ANALYSIS, DESIGN & ARCHITECTURE
  // =========================================================================
  b.addChapterHeading('Chapter 4', 'System Analysis, Design & Architecture');

  b.addSubHeading('4.1 Software Requirements Specification (SRS)');
  b.addParagraph(
    `Table 4.1 enumerates the eleven core functional and non-functional requirements governing the engineering of FairLend Research Studio, spanning machine learning accuracy, fairness auditing, real-time explainability, academic report generation, and cloud security.`
  );

  b.addTable(
    'Table 4.1: Software Requirements Specification (Functional & Non-Functional Matrix)',
    ['Req ID', 'Category', 'Requirement Specification', 'Verification Method'],
    SRS_ROWS.map((r) => [r.id, r.category, r.requirement, r.verification]),
    { fontSize: 8.1, columnStyles: { 0: { cellWidth: 16 }, 1: { cellWidth: 26 }, 3: { cellWidth: 32 } } }
  );

  b.addSubHeading('4.2 Modular Software Architecture');
  b.addParagraph(
    `The application follows a clean, strictly typed modular architecture separating pure deterministic ML computation (src/ml/*), cloud Workspace OAuth & Drive API integration (src/services/*), visual figure rendering & document exporters (src/utils/*), and reactive workspace views (src/components/*). Table 4.2 documents the eight primary architectural modules.`
  );

  b.addTable(
    'Table 4.2: Modular Architecture and Component Responsibility Specification',
    ['Module / Layer', 'Primary Responsibilities', 'Key Exports / Interfaces'],
    ARCHITECTURE_MODULES.map((m) => [m.module, m.responsibility, m.keyExports]),
    { fontSize: 8.0, columnStyles: { 0: { cellWidth: 36 } } }
  );

  b.addSubHeading('4.3 Security, Privacy & Client-Side Google Drive Integration');
  b.addParagraph(
    `Because credit records constitute sensitive personal financial information, FairLend Research Studio executes all CSV ingestion, model training, fairness evaluation, and PDF/Word report generation strictly client-side within the browser's JavaScript runtime—zero borrower rows are transmitted to third-party inference servers. When researchers optionally sign in to back up dissertations or import datasets via Google Drive API v3, OAuth 2.0 access tokens are retained exclusively in volatile JavaScript heap memory (never persisted to localStorage or cookies), automatic 401 session-expiry handling revokes stale tokens, and every mutating or destructive cloud operation (Upload, Rename, Delete) requires explicit confirmation through a dedicated React dialog.`
  );

  // =========================================================================
  // CHAPTER 5: IMPLEMENTATION & EXPERIMENTAL SETUP
  // =========================================================================
  b.addChapterHeading('Chapter 5', 'Implementation & Experimental Setup');

  b.addSubHeading('5.1 Technology Stack & Engineering Rationale');
  b.addTable(
    'Table 5.1: Technology Stack, Libraries, and Engineering Rationale',
    ['Layer', 'Technology / Library', 'Version & Architectural Role'],
    TECH_STACK_ROWS.map((t) => [t.layer, t.technology, t.versionRole]),
    { fontSize: 8.1, columnStyles: { 0: { cellWidth: 28 }, 1: { cellWidth: 38 } } }
  );

  b.addSubHeading('5.2 Hyperparameter & Reproducibility Configuration');
  b.addTable(
    'Table 5.2: Experimental Hyperparameters and Reproducibility Configuration',
    ['Model / Component', 'Parameter', 'Configured Value', 'Justification'],
    HYPERPARAM_ROWS.map((h) => [h.model, h.parameter, h.value, h.justification]),
    { fontSize: 8.0, columnStyles: { 0: { cellWidth: 30 }, 1: { cellWidth: 32 }, 2: { cellWidth: 24 } } }
  );

  b.addSubHeading('5.3 Core Algorithmic Pseudocode Listings');
  b.addCodeListing('Listing 5.1: Kamiran-Calders (2012) Pre-Processing Sample Reweighing Algorithm', [
    'INPUT:  Training records D_train = {(x_i, a_i, y_i)}, sensitive attribute A',
    'OUTPUT: Normalized non-negative weight vector omega = [omega_1, ..., omega_N]',
    '1. N <- |D_train|',
    '2. Compute empirical marginals P(A=a) and P(Y=y) across D_train',
    '3. Compute joint probabilities P(A=a, Y=y) for each cell (a, y)',
    '4. FOR each record i in 1..N DO',
    '5.     omega_i <- ( P(A = a_i) * P(Y = y_i) ) / max(P(A = a_i, Y = y_i), 1e-6)',
    '6. END FOR',
    '7. Normalize omega_i <- omega_i / mean(omega) so total effective sample size remains N',
    '8. Fit downstream classifier (LogReg / CART / RF) minimizing weighted loss Sum_i omega_i * L(x_i, y_i)',
  ]);

  b.addCodeListing('Listing 5.2: Zero-Leakage Post-Processing Group Threshold Optimization', [
    'INPUT:  Trained baseline model M, training set D_train, sensitive attribute A, target DI_min = 0.85',
    'OUTPUT: Optimal decision cutoffs (tau_priv, tau_unpriv) tuned strictly on D_train',
    '1. Compute predicted probabilities p_i = M.predictProba(x_i) for all i in D_train',
    '2. Initialize bestScore <- -Infinity, bestThresholds <- {priv: 0.50, unpriv: 0.50}',
    '3. FOR tau_p in [0.40, 0.42, ..., 0.65] DO',
    '4.     FOR tau_u in [0.25, 0.27, ..., 0.60] DO',
    '5.         Predict y_hat_i = 1 if p_i >= (a_i == priv ? tau_p : tau_u) else 0',
    '6.         Compute Acc_train, DI_train, and |EOD_train| on D_train',
    '7.         penalty <- max(0, DI_min - DI_train) * 2.5 + |EOD_train| * 0.45',
    '8.         objective <- Acc_train - penalty',
    '9.         IF objective > bestScore THEN update bestScore and bestThresholds',
    '10.    END FOR',
    '11. END FOR',
    '12. Apply frozen bestThresholds to unseen D_test (guaranteeing zero test-set leakage)',
  ]);

  b.addCodeListing('Listing 5.3: Individual Counterfactual Protected-Attribute Flip Audit', [
    'INPUT:  Applicant vector x, Baseline model M_base, Mitigated model M_mit, thresholds tau',
    'OUTPUT: Counterfactual sensitivity report across Gender, Area, Marital Status, Age Group',
    '1. Compute baseline decision y_base = (M_base.predictProba(x) >= 0.50)',
    '2. Compute mitigated decision y_mit = (M_mit.predictProba(x) >= tau[x.protectedGroup])',
    '3. FOR each protected attribute A in {Gender, PropertyArea, MaritalStatus, AgeGroup} DO',
    '4.     Construct twin applicant x_cf identical to x except x_cf[A] <- Flip(x[A])',
    '5.     Evaluate y_base_cf and y_mit_cf; flag decisionFlip = (y_base_cf != y_base)',
    '6.     Record Delta_prob = M_base.predictProba(x_cf) - M_base.predictProba(x)',
    '7. END FOR',
  ]);

  // =========================================================================
  // CHAPTER 6: EMPIRICAL RESULTS & BIAS AUDIT ANALYSIS
  // =========================================================================
  b.addChapterHeading('Chapter 6', 'Empirical Results, Multi-Attribute Bias Audit & Mitigation Analysis');

  b.addSubHeading('6.1 Baseline Supervised Classifier Performance Comparison');
  b.addParagraph(
    `All three supervised classifiers were trained on the identical stratified training partition (n = ${summary.trainCount}) and evaluated on the unseen hold-out test set (n = ${summary.testCount}). Table 6.1 summarizes eight classification metrics, while Figure 6.1 plots the corresponding Receiver Operating Characteristic (ROC) curves.`
  );

  b.addTable(
    `Table 6.1: Baseline Supervised Classifier Performance Comparison (Test Set, n = ${summary.testCount})`,
    ['Classifier', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity', 'ROC-AUC', 'Log-Loss'],
    modelIds.map((id) => {
      const m = experiment.modelEvaluations[id];
      return [
        m.modelName,
        pct(m.accuracy),
        pct(m.precision),
        pct(m.recall),
        pct(m.f1Score),
        pct(m.specificity),
        num(m.rocAuc),
        num(m.logLoss),
      ];
    }),
    { fontSize: 8.1 }
  );

  await b.addFigure(
    figures.rocCurveChart,
    'Figure 6.1: Receiver Operating Characteristic (ROC) Curves Benchmarking L2 Logistic Regression, CART, and Random Forest.'
  );

  b.addSubHeading('6.2 Confusion Matrix & Feature Importance Analysis');
  b.addParagraph(
    `Table 6.2 decomposes the error structure of the active baseline classifier (${experiment.activeBaselineEval.modelName}) across True Positives, False Positives (credit default exposure), True Negatives, and False Negatives (missed creditworthy borrowers). Table 6.3 and Figure 6.2 rank the top normalized predictive and protected drivers influencing approval scores.`
  );

  b.addTable(
    `Table 6.2: Confusion Matrix Decomposition (${experiment.activeBaselineEval.modelName}, Test Set n = ${summary.testCount})`,
    ['Actual Class \\ Predicted Class', 'Predicted Approved (Y_hat = 1)', 'Predicted Rejected (Y_hat = 0)', 'Row Total'],
    [
      ['Actual Approved (Y = 1)', `TP = ${cm.tp}`, `FN = ${cm.fn}`, String(cm.tp + cm.fn)],
      ['Actual Rejected (Y = 0)', `FP = ${cm.fp}`, `TN = ${cm.tn}`, String(cm.fp + cm.tn)],
      ['Column Total', String(cm.tp + cm.fp), String(cm.fn + cm.tn), String(cm.tp + cm.fp + cm.fn + cm.tn)],
    ],
    { fontSize: 8.4 }
  );

  b.addTable(
    `Table 6.3: Normalized Predictive & Protected Feature Importance Ranking (${experiment.activeBaselineEval.modelName})`,
    ['Rank', 'Feature Name', 'Category', 'Normalized Weight (%)', 'Direction / Risk Interpretation'],
    experiment.activeBaselineModel.featureImportances.slice(0, 10).map((f, idx) => [
      String(idx + 1),
      f.label,
      f.isProtected ? 'Protected Attribute' : 'Financial Predictor',
      `${(f.importance * 100).toFixed(1)}%`,
      f.signedWeight === undefined
        ? 'Tree Impurity Gain'
        : f.signedWeight >= 0
        ? `Positive (${signed(f.signedWeight)})`
        : `Negative (${signed(f.signedWeight)})`,
    ]),
    { fontSize: 8.1, columnStyles: { 0: { cellWidth: 12, halign: 'center' }, 3: { halign: 'right' } } }
  );

  await b.addFigure(
    figures.featureImportanceChart,
    `Figure 6.2: Top Normalized Feature Importance Drivers for ${experiment.activeBaselineEval.modelName} (Highlighting Protected Variables).`
  );

  b.addSubHeading('6.3 Multi-Attribute Algorithmic Bias Audit Across All Four Protected Traits');
  b.addParagraph(
    `To ensure comprehensive regulatory scrutiny, the active baseline model was audited simultaneously across all four protected dimensions: Gender, Property Area, Marital Status, and Age Group (Table 6.4). Focusing on the active audit attribute (${activeAttrMeta.label}), Table 6.5 details subgroup-level True Positive Rates, False Positive Rates, and Positive Predictive Values, visualized alongside mitigated parity gains in Figure 6.3.`
  );

  b.addTable(
    `Table 6.4: Multi-Attribute Baseline Algorithmic Fairness Audit Matrix (${experiment.activeBaselineEval.modelName})`,
    ['Attribute', 'Privileged Rate', 'Unprivileged Rate', 'DI Ratio', 'SPD', 'EOD', 'AOD', 'p-value', 'Verdict'],
    allAttrs.map((attr) => {
      const a = experiment.auditsByAttributeBaseline[attr];
      return [
        a.attributeLabel,
        `${a.privilegedLabel} (${pct(a.privilegedRate)})`,
        `${a.unprivilegedLabel} (${pct(a.unprivilegedRate)})`,
        num(a.disparateImpact),
        signed(a.statisticalParityDiff),
        signed(a.equalOpportunityDiff),
        signed(a.averageOddsDiff),
        a.pValue < 0.001 ? '<0.001' : num(a.pValue),
        a.status,
      ];
    }),
    { fontSize: 7.5 }
  );

  b.addTable(
    `Table 6.5: Subgroup-Level Error Rate & Approval Disparity Breakdown (${activeAttrMeta.label} — Baseline)`,
    ['Subgroup', 'Test n', 'Actual Rate', 'Predicted Rate', 'TPR (Recall)', 'FPR', 'Precision (PPV)', 'Accuracy'],
    baseAudit.subgroups.map((g) => [
      g.groupValue,
      String(g.count),
      pct(g.actualApprovalRate),
      pct(g.predictedApprovalRate),
      pct(g.tpr),
      pct(g.fpr),
      pct(g.ppv),
      pct(g.accuracy),
    ]),
    { fontSize: 8.1 }
  );

  await b.addFigure(
    figures.subgroupDisparityChart,
    `Figure 6.3: Subgroup Approval Rate Comparison Across ${activeAttrMeta.label} (Baseline vs. Mitigated Model).`
  );

  b.addSubHeading('6.4 Comparative Bias Mitigation Benchmark & Accuracy-Fairness Pareto Analysis');
  b.addParagraph(
    `Table 6.6 contrasts the unmitigated baseline against Fairness Through Unawareness, Kamiran-Calders Pre-Processing Reweighing, and Zero-Leakage Post-Processing Threshold Optimization on ${activeAttrMeta.label}. Table 6.7 and Figure 6.4 map the continuous Pareto frontier as the unprivileged decision threshold is shifted relative to the privileged baseline cutoff.`
  );

  b.addTable(
    `Table 6.6: Pre-Processing vs. Post-Processing Bias Mitigation Comparative Benchmark (${activeAttrMeta.label})`,
    ['Mitigation Strategy', 'Stage', 'Accuracy', 'F1-Score', 'DI Ratio', 'SPD', 'EOD', 'Compliance'],
    experiment.mitigationRows.map((r) => [
      r.strategyLabel,
      r.stage,
      pct(r.accuracy),
      pct(r.f1Score),
      num(r.disparateImpact),
      signed(r.statisticalParityDiff),
      signed(r.equalOpportunityDiff),
      r.status,
    ]),
    { fontSize: 7.9 }
  );

  b.addTable(
    `Table 6.7: Empirical Accuracy-Fairness Trade-Off Schedule Across Calibration Shifts (${activeAttrMeta.label})`,
    ['Threshold Shift', 'Unprivileged Cutoff', 'Test Accuracy', 'Disparate Impact (DI)', 'Equal Opp. Diff (EOD)'],
    experiment.tradeoffCurve.map((pt) => [
      pt.label,
      (0.5 - pt.shift).toFixed(2),
      pct(pt.accuracy),
      num(pt.disparateImpact),
      signed(pt.equalOpportunityDiff),
    ]),
    { fontSize: 8.2 }
  );

  await b.addFigure(
    figures.tradeoffChart,
    `Figure 6.4: Empirical Accuracy-Fairness Pareto Trade-Off Curve Across Threshold Calibration Shifts (${activeAttrMeta.label}).`
  );

  b.addSubHeading('6.5 Live Individual Counterfactual Attribute-Flip Case Studies');
  b.addParagraph(
    `Group fairness metrics guarantee macro-level demographic balance but do not alone verify individual decision invariance. Table 6.8 reports three live applicant case studies evaluated simultaneously through the active baseline and mitigated pipelines, alongside counterfactual sensitivity tests flipping each protected trait while holding income, CIBIL score, DTI, and loan amount strictly constant.`
  );

  b.addTable(
    'Table 6.8: Live Individual Counterfactual Attribute-Flip Case Studies',
    ['Case ID', 'Applicant Profile', 'Financial Summary', 'Baseline Decision', 'Mitigated Decision', 'Counterfactual Flip Sensitivity'],
    caseStudies.map((c) => [
      c.caseId,
      `${c.profileLabel} (${c.protectedProfile})`,
      c.financialSummary,
      `${c.baselineDecision} (${c.baselineProb})`,
      `${c.mitigatedDecision} (${c.mitigatedProb})`,
      c.flippedAttributes,
    ]),
    { fontSize: 7.7 }
  );

  await b.addFigure(
    figures.counterfactualPrism,
    'Figure 6.5: Counterfactual Fairness Invariance Paradigm Across Protected Demographic Attribute Flips.'
  );

  // =========================================================================
  // CHAPTER 7: SYSTEM TESTING, VALIDITY THREATS & GOVERNANCE
  // =========================================================================
  b.addChapterHeading('Chapter 7', 'System Testing, Validity Threats & Responsible Lending Governance');

  b.addSubHeading('7.1 Functional, Statistical & Security Verification Suite');
  b.addParagraph(
    `To verify mathematical correctness, zero-leakage experimental integrity, and cloud OAuth safety, ten automated and manual verification protocols were executed across the FairLend Research Studio codebase (Table 7.1).`
  );

  b.addTable(
    'Table 7.1: System Functional, Statistical & Security Verification Test Suite',
    ['Test ID', 'Test Case', 'Input Condition', 'Expected Outcome', 'Status'],
    TEST_SUITE_ROWS.map((t) => [t.id, t.testCase, t.inputCondition, t.expectedOutcome, t.status]),
    { fontSize: 7.9, columnStyles: { 0: { cellWidth: 16 }, 4: { cellWidth: 16, halign: 'center' } } }
  );

  b.addSubHeading('7.2 Threats to Validity');
  b.addBullet('Internal Validity', 'Eliminated potential post-processing overfitting by enforcing strict train-only threshold optimization (zero test-set leakage) and deterministic PRNG seeding across all model comparisons.');
  b.addBullet('Construct Validity', 'Rather than relying exclusively on Demographic Parity (DI/SPD), which can mask qualification differences, the audit pairs DI with error-rate parity metrics (EOD, AOD), calibration parity (PPD), and counterfactual individual flips.');
  b.addBullet('External Validity', 'While the default 614-record corpus models Indian retail credit distributions (CIBIL 300-900, INR income/loan brackets), the built-in CSV ingestion module allows financial institutions and examiners to validate any external real-world banking dataset instantaneously.');

  b.addSubHeading('7.3 Operational Governance Recommendations (RBI FREE-AI Alignment)');
  b.addParagraph(
    `Based on empirical evidence from Chapter 6, regulated lenders deploying ML credit underwriting models should institute four institutional safeguards: (1) ban naive "Unawareness" as a sole compliance defense because correlated proxies preserve bias; (2) enforce continuous quarterly multi-attribute audits targeting DI >= 0.80 and |EOD| <= 0.10 across Gender, Geography, Marital Status, and Age; (3) provide adverse-action explanations derived from local feature attribution for every rejected application; and (4) maintain immutable audit snapshots (PDF/Word reports and CSV cohorts) in versioned institutional cloud repositories.`
  );

  // =========================================================================
  // CHAPTER 8: CONCLUSION, LIMITATIONS & FUTURE RESEARCH SCOPE
  // =========================================================================
  b.addChapterHeading('Chapter 8', 'Conclusion, Limitations & Future Research Scope');

  b.addSubHeading('8.1 Synthesis of Key Research Findings');
  b.addParagraph(
    `This M.Sc. IT Semester III dissertation designed, built, and validated FairLend Research Studio—a transparent web-based workbench unifying retail loan approval prediction with rigorous multi-attribute algorithmic bias auditing and mitigation. Empirical testing across ${summary.totalRecords} records confirms that high-performing baseline classifiers (${experiment.activeBaselineEval.modelName}, test accuracy ${pct(experiment.activeBaselineEval.accuracy)}, ROC-AUC ${num(experiment.activeBaselineEval.rocAuc)}) can simultaneously exhibit pronounced demographic disparity on ${activeAttrMeta.label} (baseline DI = ${num(baseAudit.disparateImpact)}).`
  );
  b.addParagraph(
    `Crucially, removing the protected column alone fails to achieve full parity due to proxy correlations with property area, co-applicant income, and credit bureau histories. By contrast, disciplined fairness interventions—specifically Kamiran-Calders Sample Reweighing and Zero-Leakage Post-Processing Threshold Optimization—elevate Disparate Impact to ${num(mitAudit.disparateImpact)} while maintaining competitive predictive utility (${pct(experiment.activeMitigatedEval.accuracy)} accuracy). Combined with individual counterfactual auditing, the framework proves that predictive accuracy and equitable lending are operationally reconcilable.`
  );

  b.addSubHeading('8.2 Study Limitations');
  b.addBullet('Single-Attribute Simultaneous Tuning', 'Current threshold calibration optimizes one primary protected attribute at a time; intersectional subgroups (e.g., Rural + Female + 60+) warrant joint multi-group constraints.');
  b.addBullet('Static Snapshot Evaluation', 'Credit risk distributions shift dynamically across macroeconomic interest-rate cycles (concept drift), requiring longitudinal repayment performance tracking beyond binary approval outcomes.');
  b.addBullet('In-Browser Dataset Scale', 'Client-side TypeScript training excels for academic datasets up to ~25,000 rows; multi-million-row enterprise portfolios require distributed GPU/Spark training pipelines.');

  b.addSubHeading('8.3 Future Research Directions');
  b.addBullet('Intersectional & Multi-Objective Adversarial Debiasing', 'Extend mitigation to adversarial neural networks and subgroup fairness constraints (Kearns et al., 2018) protecting overlapping demographic intersections simultaneously.');
  b.addBullet('Causal Structural Equation Modeling', 'Incorporate full Structural Causal Models (SCMs) to distinguish legitimate creditworthiness pathways (e.g., income -> repayment) from discriminatory proxy paths.');
  b.addBullet('Actionable Algorithmic Recourse', 'Generate minimum-cost financial recourse plans (e.g., exact CIBIL improvement or down-payment reduction needed) for rejected applicants alongside counterfactual fairness checks.');

  // =========================================================================
  // REFERENCES (18 PEER-REVIEWED CITATIONS)
  // =========================================================================
  b.addChapterHeading('References', 'Peer-Reviewed Bibliography (IEEE / APA Format)');
  REFERENCES_FULL.forEach((ref, idx) => {
    b.addParagraph(`[${idx + 1}]  ${ref}`, { spaceAfter: 2.8 });
  });

  // =========================================================================
  // APPENDIX A: REPRESENTATIVE DATASET EXTRACT
  // =========================================================================
  b.addChapterHeading('Appendix A', 'Representative Stratified Loan Dataset Records Extract');
  b.addParagraph(
    `Table A.1 lists twelve stratified representative loan applications extracted directly from the active research dataset (${summary.sourceLabel}, total n = ${summary.totalRecords}), illustrating demographic diversity, financial ratios, CIBIL scores, and ground-truth approval outcomes.`
  );

  b.addTable(
    'Table A.1: Representative Stratified Loan Dataset Sample Records (12 Applications)',
    ['Loan ID', 'Gender', 'Area', 'Marital', 'Age', 'Income/mo', 'Loan (L)', 'CIBIL', 'DTI', 'Status'],
    sampleRows.map((r) => [
      r.id,
      r.gender,
      r.propertyArea,
      r.maritalStatus,
      r.ageGroup,
      `Rs. ${r.applicantIncome.toLocaleString('en-IN')}`,
      `Rs. ${r.loanAmount.toFixed(1)}L`,
      String(r.cibilScore),
      `${(r.debtToIncome * 100).toFixed(0)}%`,
      r.approved === 1 ? 'Approved' : 'Rejected',
    ]),
    { fontSize: 7.7 }
  );

  // =========================================================================
  // APPENDIX B: MATHEMATICAL PROOFS & FAIRNESS IDENTITIES
  // =========================================================================
  b.addChapterHeading('Appendix B', 'Mathematical Proofs & Fairness Identities');

  b.addSubHeading('B.1 Proof of Statistical Independence Under Kamiran-Calders Reweighing');
  b.addParagraph(
    `Theorem: Assigning non-negative sample weight omega(a, y) = [P(A=a) * P(Y=y)] / P(A=a, Y=y) to every training instance (x_i, a_i, y_i) induces a reweighted empirical distribution P_w under which protected attribute A and target label Y are exactly statistically independent: P_w(Y=1 | A=unpriv) = P_w(Y=1 | A=priv).`
  );
  b.addFormulaBox([
    'Proof:',
    '  P_w(A = a, Y = y) = (1 / N) * Sum_{i: a_i=a, y_i=y} omega(a, y)',
    '                    = P(A = a, Y = y) * [ (P(A = a) * P(Y = y)) / P(A = a, Y = y) ]',
    '                    = P(A = a) * P(Y = y).',
    '  Therefore, P_w(Y = 1 | A = a) = P_w(A = a, Y = 1) / P_w(A = a) = P(Y = 1),',
    '  which is invariant across all subgroups a in A, yielding DI_w = 1.000 and SPD_w = 0.000.  Q.E.D.',
  ]);

  b.addSubHeading('B.2 Chouldechova (2017) Calibration-Error Rate Trade-Off Identity');
  b.addParagraph(
    `Theorem: For any binary classifier evaluated on a subgroup with base approval prevalence p = P(Y=1), positive predictive value PPV, false positive rate FPR, and false negative rate FNR = 1 - TPR, the following exact algebraic identity holds:`
  );
  b.addFormulaBox([
    'Identity:',
    '  FPR = [ p / (1 - p) ] * [ (1 - PPV) / PPV ] * (1 - FNR).',
    '',
    'Corollary (Impossibility Under Unequal Base Rates):',
    '  If two subgroups have different base approval rates (p_priv != p_unpriv) and the classifier is',
    '  imperfect (PPV < 1), then enforcing equal calibration (PPV_priv = PPV_unpriv) mathematically',
    '  forces either FPR_priv != FPR_unpriv or FNR_priv != FNR_unpriv (or both).  Q.E.D.',
  ]);

  b.addSubHeading('B.3 Monotonicity of Post-Processing Threshold Calibration');
  b.addParagraph(
    `Proposition: For any continuous score distribution S = M(x) on subgroup A = unpriv, decreasing threshold tau_unpriv monotonically increases (or preserves) both selection rate P(S >= tau_unpriv) and true positive rate TPR_unpriv = P(S >= tau_unpriv | Y=1), guaranteeing that a feasible threshold pair exists to satisfy DI >= 0.80 whenever the unprivileged score support overlaps the decision interval.`
  );

  // =========================================================================
  // APPENDIX C: M.SC. IT EXTERNAL VIVA VOCE Q&A GUIDE (OPTIONAL)
  // =========================================================================
  if (includeViva) {
    b.addChapterHeading('Appendix C', 'M.Sc. IT External Viva Voce Defense Q&A Preparation Guide');
    b.addParagraph(
      `This appendix equips the candidate with twelve rigorous question-and-answer defenses covering machine learning theory, statistical fairness mathematics, proxy bias, zero-leakage validation, and RBI FREE-AI governance typically examined during University of Mumbai M.Sc. IT external viva evaluations.`
    );
    VIVA_QA_FULL.forEach((item, idx) => {
      b.ensureSpace(22);
      b.doc.setFont('times', 'bold');
      b.doc.setFontSize(10.2);
      b.doc.setTextColor(...COLOR_NAVY);
      const qLines = b.doc.splitTextToSize(sanitizePdfText(`Q${idx + 1}. ${item.q}`), CONTENT_W);
      b.doc.text(qLines, MARGIN_LEFT, b.cursorY);
      b.cursorY += qLines.length * 4.7 + 1.2;

      b.addParagraph(item.a, { indent: 3, spaceAfter: 4.0 });
    });
  }

  // =========================================================================
  // POPULATE RESERVED TABLE OF CONTENTS PAGE WITH EXACT LIVE PAGE NUMBERS
  // =========================================================================
  b.doc.setPage(tocPageNumber);
  b.cursorY = MARGIN_TOP;
  b.doc.setFont('times', 'bold');
  b.doc.setFontSize(15);
  b.doc.setTextColor(...COLOR_NAVY);
  b.doc.text('TABLE OF CONTENTS', MARGIN_LEFT + CONTENT_W / 2, b.cursorY, { align: 'center' });
  b.cursorY += 3;
  b.doc.setDrawColor(...COLOR_NAVY);
  b.doc.setLineWidth(0.5);
  b.doc.line(MARGIN_LEFT, b.cursorY, MARGIN_LEFT + CONTENT_W, b.cursorY);
  b.cursorY += 7;

  const ch1Start = b.chapterOneRawPage > 0 ? b.chapterOneRawPage : 9;
  const tocRows: string[][] = [
    ['Front Matter', 'Title Page', 'i'],
    ...b.tocEntries.map((e) => [
      e.section,
      e.title,
      e.isFrontMatter ? toRoman(e.rawPage) : String(e.rawPage - ch1Start + 1),
    ]),
  ];

  autoTable(b.doc, {
    startY: b.cursorY,
    margin: { left: MARGIN_LEFT, right: MARGIN_RIGHT, top: MARGIN_TOP, bottom: MARGIN_BOTTOM },
    head: [['Section', 'Dissertation Chapter / Title', 'Page']],
    body: tocRows.map((row) => row.map((c) => sanitizePdfText(c))),
    theme: 'grid',
    styles: {
      font: 'times',
      fontSize: 8.6,
      cellPadding: 2.1,
      textColor: COLOR_DARK,
      lineColor: COLOR_BORDER,
      lineWidth: 0.2,
    },
    headStyles: {
      fillColor: COLOR_NAVY,
      textColor: [255, 255, 255],
      fontStyle: 'bold',
    },
    alternateRowStyles: {
      fillColor: COLOR_LIGHT_BG,
    },
    columnStyles: {
      0: { cellWidth: 26, fontStyle: 'bold' },
      2: { cellWidth: 16, halign: 'right', fontStyle: 'bold' },
    },
  });

  // Stamp headers and page numbers across all pages (except Cover Page)
  b.stampHeadersAndFooters(meta);

  return b.doc;
}

export async function downloadPdfReportWithImages(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  records: LoanRecord[],
  options?: { includeViva?: boolean }
): Promise<void> {
  const doc = await generateResearchReportPdfDoc(
    meta,
    summary,
    experiment,
    activeAttribute,
    records,
    options
  );
  const safeStudent = meta.studentName.trim().replace(/\s+/g, '_') || 'Student';
  doc.save(`MScIT_Sem3_Research_Project_${safeStudent}.pdf`);
}

export async function generateResearchReportPdfBlob(
  meta: StudentReportMeta,
  summary: DatasetSummary,
  experiment: FullExperimentBundle,
  activeAttribute: SensitiveAttribute,
  records: LoanRecord[],
  options?: { includeViva?: boolean }
): Promise<Blob> {
  const doc = await generateResearchReportPdfDoc(
    meta,
    summary,
    experiment,
    activeAttribute,
    records,
    options
  );
  return doc.output('blob');
}
