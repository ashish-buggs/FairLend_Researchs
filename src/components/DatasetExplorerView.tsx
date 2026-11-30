import React, { useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, Search, Upload, RotateCcw } from 'lucide-react';
import { DatasetSummary, LoanRecord } from '../ml/types';
import { exportDatasetToCsv, parseUploadedCsv } from '../ml/dataset';
import { triggerFileDownload } from '../utils/documentExport';

interface DatasetExplorerViewProps {
  records: LoanRecord[];
  summary: DatasetSummary;
  isCustomDataset: boolean;
  onUploadCustomDataset: (records: LoanRecord[], filename: string) => void;
  onResetDefaultDataset: () => void;
}

const PAGE_SIZE = 15;

export const DatasetExplorerView: React.FC<DatasetExplorerViewProps> = ({
  records,
  summary,
  isCustomDataset,
  onUploadCustomDataset,
  onResetDefaultDataset,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [search, setSearch] = useState('');
  const [genderFilter, setGenderFilter] = useState<'All' | 'Male' | 'Female'>('All');
  const [areaFilter, setAreaFilter] = useState<'All' | 'Urban' | 'Semiurban' | 'Rural'>('All');
  const [statusFilter, setStatusFilter] = useState<'All' | 'Approved' | 'Rejected'>('All');
  const [page, setPage] = useState(1);
  const [uploadStatus, setUploadStatus] = useState<{ type: 'success' | 'error'; message: string } | null>(
    null
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return records.filter((r) => {
      if (genderFilter !== 'All' && r.gender !== genderFilter) return false;
      if (areaFilter !== 'All' && r.propertyArea !== areaFilter) return false;
      if (statusFilter === 'Approved' && r.approved !== 1) return false;
      if (statusFilter === 'Rejected' && r.approved !== 0) return false;
      if (q) {
        return (
          r.id.toLowerCase().includes(q) ||
          r.propertyArea.toLowerCase().includes(q) ||
          r.gender.toLowerCase().includes(q) ||
          r.ageGroup.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [records, search, genderFilter, areaFilter, statusFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageSlice = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  // Exploratory Data Analysis: Approval rate by CIBIL Score Tier
  const cibilBands = useMemo(() => {
    const tiers = [
      { label: '< 600', min: 0, max: 599 },
      { label: '600–674', min: 600, max: 674 },
      { label: '675–749', min: 675, max: 749 },
      { label: '750–799', min: 750, max: 799 },
      { label: '800+', min: 800, max: 950 },
    ];
    return tiers.map((t) => {
      const sub = records.filter((r) => r.cibilScore >= t.min && r.cibilScore <= t.max);
      const app = sub.filter((r) => r.approved === 1).length;
      return {
        band: t.label,
        count: sub.length,
        approvalRate: sub.length > 0 ? Number(((app / sub.length) * 100).toFixed(1)) : 0,
      };
    });
  }, [records]);

  const demoApprovalData = useMemo(() => {
    return [
      ...summary.byAttribute.gender.map((g) => ({
        group: `Gender: ${g.group}`,
        approvalRate: Number((g.approvalRate * 100).toFixed(1)),
      })),
      ...summary.byAttribute.propertyArea.map((a) => ({
        group: `Area: ${a.group}`,
        approvalRate: Number((a.approvalRate * 100).toFixed(1)),
      })),
    ];
  }, [summary]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result || '');
      const parsed = parseUploadedCsv(text);
      if (parsed.error) {
        setUploadStatus({ type: 'error', message: parsed.error });
      } else {
        onUploadCustomDataset(parsed.records, file.name);
        setPage(1);
        setUploadStatus({
          type: 'success',
          message: `Loaded ${parsed.records.length} records from ${file.name}. All ML models, bias audits, and report tables have been recalculated.`,
        });
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleDownloadCsv = () => {
    const csv = exportDatasetToCsv(records);
    triggerFileDownload(csv, 'loan_approval_research_dataset.csv', 'text/csv;charset=utf-8');
  };

  return (
    <div className="space-y-8">
      {/* Header & CSV Actions */}
      <div className="border-b border-slate-200 pb-6 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs font-medium text-slate-500">
            Exploratory Data Analysis &amp; External Dataset Verification
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Loan Dataset Explorer &amp; CSV Benchmark Loader
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl leading-relaxed">
            Inspect the {summary.totalRecords} retail credit records used for training and evaluation, verify demographic distributions, export the CSV for external Python/R validation, or upload your own CSV dataset.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload Custom CSV
          </button>
          <button
            type="button"
            onClick={handleDownloadCsv}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download CSV
          </button>
          {isCustomDataset && (
            <button
              type="button"
              onClick={() => {
                onResetDefaultDataset();
                setUploadStatus(null);
              }}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Benchmark
            </button>
          )}
        </div>
      </div>

      {uploadStatus && (
        <div
          className={`px-4 py-3 text-sm rounded-lg border ${
            uploadStatus.type === 'success'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
              : 'bg-red-50 border-red-200 text-red-900'
          }`}
        >
          {uploadStatus.message}
        </div>
      )}

      {/* EDA Summary Strip */}
      <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Mean Applicant Income</p>
          <p className="text-xl font-semibold font-mono tabular-nums text-slate-900">
            ₹{Math.round(summary.avgApplicantIncome).toLocaleString('en-IN')}
          </p>
          <p className="text-xs text-slate-500">Monthly primary earner average</p>
        </div>
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Mean Loan Principal</p>
          <p className="text-xl font-semibold font-mono tabular-nums text-slate-900">
            ₹{summary.avgLoanAmount.toFixed(1)} Lakhs
          </p>
          <p className="text-xs text-slate-500">Across {summary.totalRecords} applications</p>
        </div>
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Mean CIBIL Score</p>
          <p className="text-xl font-semibold font-mono tabular-nums text-slate-900">
            {Math.round(summary.avgCibilScore)}
          </p>
          <p className="text-xs text-slate-500">
            Clean credit history: {(summary.cleanCreditShare * 100).toFixed(1)}%
          </p>
        </div>
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Historical Approval Rate</p>
          <p className="text-xl font-semibold font-mono tabular-nums text-slate-900">
            {(summary.overallApprovalRate * 100).toFixed(1)}%
          </p>
          <p className="text-xs text-slate-500 truncate">Source: {summary.sourceLabel}</p>
        </div>
      </section>

      {/* Two EDA Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-lg p-6">
          <h2 className="text-base font-semibold text-slate-900">
            01. Historical Approval Rate by CIBIL Credit Tier
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Verifies monotonic creditworthiness relationship across CIBIL score brackets.
          </p>
          <div className="h-[230px]">
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={cibilBands} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="band" tick={{ fontSize: 11, fill: '#334155', fontFamily: 'IBM Plex Mono' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }} />
                <Tooltip
                  formatter={(v: unknown) => [`${v}%`, 'Approval Rate']}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Bar dataKey="approvalRate" fill="#1d4ed8" radius={[3, 3, 0, 0]} barSize={32} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-lg p-6">
          <h2 className="text-base font-semibold text-slate-900">
            02. Ground-Truth Approval Rate by Gender &amp; Property Area
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Highlights historical base-rate disparities embedded in legacy credit records prior to training.
          </p>
          <div className="h-[230px]">
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={demoApprovalData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="group" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#475569', fontFamily: 'IBM Plex Mono' }} />
                <Tooltip
                  formatter={(v: unknown) => [`${v}%`, 'Historical Approval Rate']}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Bar dataKey="approvalRate" fill="#334155" radius={[3, 3, 0, 0]} barSize={32} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Filterable Data Grid */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="relative w-full md:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Search Loan ID, area, age..."
              className="w-full pl-9 pr-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={genderFilter}
              onChange={(e) => {
                setGenderFilter(e.target.value as 'All' | 'Male' | 'Female');
                setPage(1);
              }}
              className="px-2.5 py-1.5 bg-white border border-slate-300 rounded-md text-slate-700"
            >
              <option value="All">All Genders</option>
              <option value="Male">Male</option>
              <option value="Female">Female</option>
            </select>

            <select
              value={areaFilter}
              onChange={(e) => {
                setAreaFilter(e.target.value as 'All' | 'Urban' | 'Semiurban' | 'Rural');
                setPage(1);
              }}
              className="px-2.5 py-1.5 bg-white border border-slate-300 rounded-md text-slate-700"
            >
              <option value="All">All Areas</option>
              <option value="Urban">Urban</option>
              <option value="Semiurban">Semiurban</option>
              <option value="Rural">Rural</option>
            </select>

            <select
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as 'All' | 'Approved' | 'Rejected');
                setPage(1);
              }}
              className="px-2.5 py-1.5 bg-white border border-slate-300 rounded-md text-slate-700"
            >
              <option value="All">All Decisions</option>
              <option value="Approved">Approved (Y)</option>
              <option value="Rejected">Rejected (N)</option>
            </select>

            <span className="text-slate-500 font-mono tabular-nums ml-1">
              {filtered.length} rows
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                <th className="py-3 px-4">Loan ID</th>
                <th className="py-3 px-3">Gender</th>
                <th className="py-3 px-3">Area</th>
                <th className="py-3 px-3">Marital</th>
                <th className="py-3 px-3">Age</th>
                <th className="py-3 px-3 text-right">Income (₹)</th>
                <th className="py-3 px-3 text-right">Loan (₹L)</th>
                <th className="py-3 px-3 text-right">CIBIL</th>
                <th className="py-3 px-3 text-right">DTI</th>
                <th className="py-3 px-4 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-xs">
              {pageSlice.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-10 text-center text-slate-500">
                    No loan records match the active filter criteria.
                  </td>
                </tr>
              ) : (
                pageSlice.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-mono tabular-nums font-medium text-slate-900">
                      {r.id}
                    </td>
                    <td className="py-2.5 px-3 text-slate-700">{r.gender}</td>
                    <td className="py-2.5 px-3 text-slate-700">{r.propertyArea}</td>
                    <td className="py-2.5 px-3 text-slate-700">{r.maritalStatus}</td>
                    <td className="py-2.5 px-3 font-mono tabular-nums text-slate-600">{r.ageGroup}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                      {r.applicantIncome.toLocaleString('en-IN')}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                      {r.loanAmount.toFixed(1)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                      {r.cibilScore}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {(r.debtToIncome * 100).toFixed(0)}%
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right font-medium ${
                        r.approved === 1 ? 'text-emerald-700' : 'text-red-700'
                      }`}
                    >
                      {r.approved === 1 ? 'Approved' : 'Rejected'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="px-6 py-3 border-t border-slate-200 bg-slate-50/50 flex items-center justify-between text-xs text-slate-600">
          <span className="font-mono tabular-nums">
            Page {safePage} of {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="px-3 py-1.5 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="px-3 py-1.5 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
