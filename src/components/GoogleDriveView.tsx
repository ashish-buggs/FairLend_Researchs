import React, { useCallback, useEffect, useState } from 'react';
import { User } from 'firebase/auth';
import {
  Database,
  ExternalLink,
  FileText,
  LogOut,
  Pencil,
  RefreshCw,
  Search,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import {
  DatasetSummary,
  LoanRecord,
  SensitiveAttribute,
  StudentReportMeta,
} from '../ml/types';
import { FullExperimentBundle } from '../ml/fairness';
import { exportDatasetToCsv, parseUploadedCsv } from '../ml/dataset';
import { generateWordHtmlDocument } from '../utils/documentExport';
import { generateResearchReportPdfBlob } from '../utils/pdfExport';
import { buildEmbeddedFiguresBundle } from '../utils/reportFigures';
import {
  deleteDriveFile,
  downloadDriveFileText,
  DriveAuthExpiredError,
  DriveFileItem,
  listDriveFiles,
  renameDriveFile,
  uploadMultipartToDrive,
} from '../services/googleDriveApi';
import { GoogleSignInButton } from './GoogleSignInButton';

interface GoogleDriveViewProps {
  user: User | null;
  accessToken: string | null;
  isLoggingIn: boolean;
  onSignIn: () => Promise<void>;
  onSignOut: () => Promise<void>;
  onAuthExpired: () => void;
  records: LoanRecord[];
  summary: DatasetSummary;
  experiment: FullExperimentBundle;
  activeAttribute: SensitiveAttribute;
  reportMeta: StudentReportMeta;
  onLoadDriveDataset: (records: LoanRecord[], filename: string) => void;
}

type PendingAction =
  | { type: 'upload_pdf'; fileName: string }
  | { type: 'upload_gdoc'; fileName: string }
  | { type: 'upload_word'; fileName: string }
  | { type: 'upload_csv'; fileName: string }
  | { type: 'rename'; file: DriveFileItem }
  | { type: 'delete'; file: DriveFileItem };

function formatFileSize(bytesStr?: string): string {
  if (!bytesStr) return '—';
  const bytes = Number(bytesStr);
  if (Number.isNaN(bytes) || bytes <= 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatMimeLabel(mimeType: string, fileName: string): string {
  if (mimeType === 'application/vnd.google-apps.document') return 'Google Doc';
  if (mimeType === 'application/vnd.google-apps.spreadsheet') return 'Google Sheet';
  if (mimeType === 'application/vnd.google-apps.folder') return 'Folder';
  if (mimeType === 'text/csv' || fileName.toLowerCase().endsWith('.csv')) return 'CSV Dataset';
  if (
    mimeType === 'application/msword' ||
    mimeType === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' ||
    fileName.toLowerCase().endsWith('.doc') ||
    fileName.toLowerCase().endsWith('.docx')
  ) {
    return 'Word Document';
  }
  if (mimeType === 'application/pdf') return 'PDF';
  return 'File';
}

function formatDate(iso?: string): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleDateString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
    });
  } catch {
    return '—';
  }
}

export const GoogleDriveView: React.FC<GoogleDriveViewProps> = ({
  user,
  accessToken,
  isLoggingIn,
  onSignIn,
  onSignOut,
  onAuthExpired,
  records,
  summary,
  experiment,
  activeAttribute,
  reportMeta,
  onLoadDriveDataset,
}) => {
  const [files, setFiles] = useState<DriveFileItem[]>([]);
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [filterType, setFilterType] = useState<'all' | 'csv' | 'docs'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [statusMessage, setStatusMessage] = useState<{
    type: 'success' | 'error';
    text: string;
    link?: string;
  } | null>(null);
  const [busyAction, setBusyAction] = useState(false);
  const [loadingCsvId, setLoadingCsvId] = useState<string | null>(null);

  // Explicit confirmation dialog state for all mutating/destructive operations
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);
  const [renameDraft, setRenameDraft] = useState('');

  const handleApiError = useCallback(
    (err: unknown) => {
      if (err instanceof DriveAuthExpiredError) {
        onAuthExpired();
        setStatusMessage({ type: 'error', text: err.message });
      } else {
        setStatusMessage({
          type: 'error',
          text: err instanceof Error ? err.message : 'Google Drive operation failed.',
        });
      }
    },
    [onAuthExpired]
  );

  const fetchFiles = useCallback(async () => {
    if (!accessToken) return;
    setLoadingFiles(true);
    try {
      const result = await listDriveFiles(accessToken, {
        query: searchQuery,
        filterType,
        pageSize: 30,
      });
      setFiles(result);
    } catch (err) {
      handleApiError(err);
    } finally {
      setLoadingFiles(false);
    }
  }, [accessToken, searchQuery, filterType, handleApiError]);

  useEffect(() => {
    if (accessToken) {
      void fetchFiles();
    } else {
      setFiles([]);
    }
  }, [accessToken, filterType, fetchFiles]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void fetchFiles();
  };

  const handleLoadCsvFromDrive = async (file: DriveFileItem) => {
    if (!accessToken) {
      onAuthExpired();
      return;
    }
    setLoadingCsvId(file.id);
    setStatusMessage(null);
    try {
      const csvText = await downloadDriveFileText(accessToken, file.id);
      const parsed = parseUploadedCsv(csvText);
      if (parsed.error) {
        setStatusMessage({ type: 'error', text: `Could not load "${file.name}": ${parsed.error}` });
      } else {
        onLoadDriveDataset(parsed.records, `Drive: ${file.name}`);
        setStatusMessage({
          type: 'success',
          text: `Imported ${parsed.records.length} loan records from "${file.name}". All ML models, bias audits, and research report figures are now updated.`,
        });
      }
    } catch (err) {
      handleApiError(err);
    } finally {
      setLoadingCsvId(null);
    }
  };

  const openConfirmUpload = (kind: 'upload_pdf' | 'upload_gdoc' | 'upload_word' | 'upload_csv') => {
    const safeStudent = reportMeta.studentName.trim().replace(/\s+/g, '_') || 'Student';
    if (kind === 'upload_pdf') {
      setPendingAction({
        type: 'upload_pdf',
        fileName: `MScIT_Sem3_Research_Project_${safeStudent}.pdf`,
      });
    } else if (kind === 'upload_gdoc') {
      setPendingAction({
        type: 'upload_gdoc',
        fileName: `MScIT_Sem3_Research_Project_${safeStudent}`,
      });
    } else if (kind === 'upload_word') {
      setPendingAction({
        type: 'upload_word',
        fileName: `MScIT_Sem3_Research_Project_${safeStudent}.doc`,
      });
    } else {
      setPendingAction({
        type: 'upload_csv',
        fileName: `Loan_Approval_Research_Dataset_${summary.totalRecords}_rows.csv`,
      });
    }
  };

  const openConfirmRename = (file: DriveFileItem) => {
    setRenameDraft(file.name);
    setPendingAction({ type: 'rename', file });
  };

  const openConfirmDelete = (file: DriveFileItem) => {
    setPendingAction({ type: 'delete', file });
  };

  const executeConfirmedAction = async () => {
    if (!pendingAction || !accessToken) return;
    setBusyAction(true);
    setStatusMessage(null);

    try {
      if (pendingAction.type === 'upload_pdf') {
        const pdfBlob = await generateResearchReportPdfBlob(
          reportMeta,
          summary,
          experiment,
          activeAttribute,
          records
        );
        const created = await uploadMultipartToDrive(accessToken, {
          fileName: pendingAction.fileName,
          content: pdfBlob,
          contentMimeType: 'application/pdf',
          description: 'M.Sc. IT Semester III Research Project PDF Dissertation — Loan Approval Prediction & Bias Analysis',
        });
        setStatusMessage({
          type: 'success',
          text: `Saved PDF dissertation "${created.name}" (with all 8 figures and 18 tables) to your Google Drive.`,
          link: created.webViewLink,
        });
        await fetchFiles();
      } else if (pendingAction.type === 'upload_gdoc') {
        const figures = await buildEmbeddedFiguresBundle(experiment, activeAttribute);
        const html = generateWordHtmlDocument(
          reportMeta,
          summary,
          experiment,
          activeAttribute,
          figures,
          records
        );
        const created = await uploadMultipartToDrive(accessToken, {
          fileName: pendingAction.fileName,
          content: html,
          contentMimeType: 'text/html; charset=UTF-8',
          targetDriveMimeType: 'application/vnd.google-apps.document',
          description: 'M.Sc. IT Semester III Research Project (~40-Page Dissertation) — Loan Approval Prediction & Bias Analysis',
        });
        setStatusMessage({
          type: 'success',
          text: `Saved "${created.name}" as a Google Doc in your Google Drive with the full ~40-page dissertation and all 8 embedded figures.`,
          link: created.webViewLink,
        });
        await fetchFiles();
      } else if (pendingAction.type === 'upload_word') {
        const figures = await buildEmbeddedFiguresBundle(experiment, activeAttribute);
        const html = generateWordHtmlDocument(
          reportMeta,
          summary,
          experiment,
          activeAttribute,
          figures,
          records
        );
        const created = await uploadMultipartToDrive(accessToken, {
          fileName: pendingAction.fileName,
          content: html,
          contentMimeType: 'application/msword; charset=UTF-8',
          description: 'M.Sc. IT Semester III Word Dissertation (~40 Pages, .doc)',
        });
        setStatusMessage({
          type: 'success',
          text: `Uploaded "${created.name}" (~40-page dissertation with 8 figures) to your Google Drive.`,
          link: created.webViewLink,
        });
        await fetchFiles();
      } else if (pendingAction.type === 'upload_csv') {
        const csv = exportDatasetToCsv(records);
        const created = await uploadMultipartToDrive(accessToken, {
          fileName: pendingAction.fileName,
          content: csv,
          contentMimeType: 'text/csv; charset=UTF-8',
          description: 'Loan Approval Prediction & Bias Analysis Research Dataset',
        });
        setStatusMessage({
          type: 'success',
          text: `Saved dataset "${created.name}" (${records.length} rows) to your Google Drive.`,
          link: created.webViewLink,
        });
        await fetchFiles();
      } else if (pendingAction.type === 'rename') {
        const trimmed = renameDraft.trim();
        if (!trimmed) {
          setBusyAction(false);
          return;
        }
        const updated = await renameDriveFile(accessToken, pendingAction.file.id, trimmed);
        setStatusMessage({
          type: 'success',
          text: `Renamed file to "${updated.name}".`,
        });
        await fetchFiles();
      } else if (pendingAction.type === 'delete') {
        await deleteDriveFile(accessToken, pendingAction.file.id);
        setStatusMessage({
          type: 'success',
          text: `Permanently deleted "${pendingAction.file.name}" from Google Drive.`,
        });
        await fetchFiles();
      }
      setPendingAction(null);
    } catch (err) {
      handleApiError(err);
      setPendingAction(null);
    } finally {
      setBusyAction(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="border-b border-slate-200 pb-6 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs font-medium text-slate-500">
            Google Workspace Cloud Integration <span aria-hidden="true">·</span> Submission Backup &amp; Dataset Sync
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Google Drive Research Repository
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl leading-relaxed">
            Save your M.Sc. IT Research Project report (with all 8 figures) directly as a Google Doc or Word file, back up your loan datasets, or import any CSV file from Google Drive straight into the ML and Bias Analysis workbench.
          </p>
        </div>

        {user && accessToken ? (
          <div className="flex items-center gap-4 shrink-0">
            <div className="text-right">
              <p className="text-sm font-semibold text-slate-900">
                {user.displayName || 'Google Account'}
              </p>
              <p className="text-xs text-slate-500">{user.email}</p>
            </div>
            <button
              type="button"
              onClick={() => void onSignOut()}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign Out
            </button>
          </div>
        ) : (
          <GoogleSignInButton
            onClick={() => void onSignIn()}
            disabled={isLoggingIn}
            label={isLoggingIn ? 'Signing in...' : 'Sign in with Google'}
          />
        )}
      </div>

      {statusMessage && (
        <div
          className={`px-4 py-3 text-sm rounded-lg border flex flex-wrap items-center justify-between gap-3 ${
            statusMessage.type === 'success'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
              : 'bg-red-50 border-red-200 text-red-900'
          }`}
        >
          <span>{statusMessage.text}</span>
          {statusMessage.link && (
            <a
              href={statusMessage.link}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-800 hover:underline whitespace-nowrap shrink-0"
            >
              Open in Google Drive
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          )}
        </div>
      )}

      {/* Unauthenticated Gate */}
      {!user || !accessToken ? (
        <section className="bg-white border border-slate-200 rounded-lg p-10 text-center max-w-2xl mx-auto space-y-5">
          <div className="space-y-2">
            <h2 className="text-lg font-semibold text-slate-900">
              Connect Google Drive to Sync Your Research Project
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Sign in with your Google account to save your live M.Sc. IT dissertation directly to Google Docs, upload Word and CSV research backups, or import external loan datasets stored in your Drive. Access tokens remain strictly in browser memory for your current session.
            </p>
          </div>
          <div className="flex justify-center pt-1">
            <GoogleSignInButton
              onClick={() => void onSignIn()}
              disabled={isLoggingIn}
              label={isLoggingIn ? 'Signing in...' : 'Sign in with Google'}
            />
          </div>
        </section>
      ) : (
        <>
          {/* Direct Cloud Submission & Backup Actions */}
          <section className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
            <div className="p-6 flex flex-col justify-between gap-4">
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-500">Submission-Ready PDF</p>
                <h2 className="text-base font-semibold text-slate-900">
                  Save Dissertation as PDF
                </h2>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Uploads the A4-formatted University of Mumbai PDF dissertation with dynamic page numbers, 18 tables, and all 8 embedded figures directly to Drive.
                </p>
              </div>
              <button
                type="button"
                disabled={busyAction}
                onClick={() => openConfirmUpload('upload_pdf')}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <UploadCloud className="w-3.5 h-3.5" />
                Save PDF (.pdf)
              </button>
            </div>

            <div className="p-6 flex flex-col justify-between gap-4">
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-500">Native Cloud Dissertation</p>
                <h2 className="text-base font-semibold text-slate-900">
                  Save Report as Google Doc
                </h2>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Converts your complete M.Sc. IT dissertation—including all live tables and 8 figures—into an editable Google Doc for sharing with your project guide.
                </p>
              </div>
              <button
                type="button"
                disabled={busyAction}
                onClick={() => openConfirmUpload('upload_gdoc')}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <UploadCloud className="w-3.5 h-3.5" />
                Save as Google Doc
              </button>
            </div>

            <div className="p-6 flex flex-col justify-between gap-4">
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-500">University Print Backup</p>
                <h2 className="text-base font-semibold text-slate-900">
                  Save Word Draft (.doc)
                </h2>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Uploads the A4-formatted Times New Roman Word dissertation with embedded offline images directly to your Google Drive root folder.
                </p>
              </div>
              <button
                type="button"
                disabled={busyAction}
                onClick={() => openConfirmUpload('upload_word')}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <FileText className="w-3.5 h-3.5" />
                Upload Word (.doc)
              </button>
            </div>

            <div className="p-6 flex flex-col justify-between gap-4">
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-500">Empirical Dataset Archive</p>
                <h2 className="text-base font-semibold text-slate-900">
                  Save Active Dataset (.csv)
                </h2>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Archives all <span className="font-mono tabular-nums">{records.length}</span> active loan applicant records to Google Drive for reproducible Viva Voce verification.
                </p>
              </div>
              <button
                type="button"
                disabled={busyAction}
                onClick={() => openConfirmUpload('upload_csv')}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
              >
                <Database className="w-3.5 h-3.5" />
                Upload CSV ({records.length} rows)
              </button>
            </div>
          </section>

          {/* Drive File Explorer */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 flex flex-col md:flex-row md:items-center justify-between gap-3">
              <form onSubmit={handleSearchSubmit} className="relative w-full md:w-80 flex gap-2">
                <div className="relative flex-1">
                  <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search your Google Drive files..."
                    className="w-full pl-9 pr-3 py-1.5 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                  />
                </div>
                <button
                  type="submit"
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Search
                </button>
              </form>

              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      { id: 'all', label: 'All Files' },
                      { id: 'csv', label: 'CSV Datasets' },
                      { id: 'docs', label: 'Reports & Docs' },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setFilterType(tab.id)}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        filterType === tab.id
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => void fetchFiles()}
                  disabled={loadingFiles}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loadingFiles ? 'animate-spin' : ''}`} />
                  Refresh
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-600">
                    <th className="py-3 px-6">File Name</th>
                    <th className="py-3 px-4">Type</th>
                    <th className="py-3 px-4">Last Modified</th>
                    <th className="py-3 px-4 text-right">Size</th>
                    <th className="py-3 px-6 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 text-sm">
                  {loadingFiles ? (
                    Array.from({ length: 5 }).map((_, idx) => (
                      <tr key={idx}>
                        <td colSpan={5} className="py-3.5 px-6">
                          <div className="h-4 bg-slate-100 rounded w-3/4 animate-pulse" />
                        </td>
                      </tr>
                    ))
                  ) : files.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="py-10 px-6 text-center text-sm text-slate-500">
                        No matching files found in your Google Drive. Save your research report or upload a CSV dataset above to get started.
                      </td>
                    </tr>
                  ) : (
                    files.map((file) => {
                      const isCsv =
                        file.mimeType === 'text/csv' ||
                        file.name.toLowerCase().endsWith('.csv');
                      return (
                        <tr key={file.id} className="hover:bg-slate-50">
                          <td className="py-3 px-6 font-medium text-slate-900 max-w-xs truncate">
                            {file.name}
                          </td>
                          <td className="py-3 px-4 text-xs text-slate-600 whitespace-nowrap">
                            {formatMimeLabel(file.mimeType, file.name)}
                          </td>
                          <td className="py-3 px-4 text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap">
                            {formatDate(file.modifiedTime)}
                          </td>
                          <td className="py-3 px-4 text-right text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap">
                            {formatFileSize(file.size)}
                          </td>
                          <td className="py-3 px-6 text-right">
                            <div className="inline-flex items-center justify-end gap-3 text-xs">
                              {isCsv && (
                                <button
                                  type="button"
                                  disabled={loadingCsvId === file.id}
                                  onClick={() => void handleLoadCsvFromDrive(file)}
                                  className="font-medium text-blue-700 hover:text-blue-900 hover:underline whitespace-nowrap cursor-pointer disabled:opacity-50"
                                >
                                  {loadingCsvId === file.id ? 'Loading...' : 'Load into ML Lab'}
                                </button>
                              )}
                              {file.webViewLink && (
                                <a
                                  href={file.webViewLink}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 text-slate-600 hover:text-slate-900 whitespace-nowrap"
                                  title="Open in Google Drive"
                                >
                                  Open
                                  <ExternalLink className="w-3 h-3" />
                                </a>
                              )}
                              <button
                                type="button"
                                onClick={() => openConfirmRename(file)}
                                className="inline-flex items-center gap-1 text-slate-600 hover:text-slate-900 whitespace-nowrap cursor-pointer"
                                title="Rename file"
                              >
                                <Pencil className="w-3 h-3" />
                                Rename
                              </button>
                              <button
                                type="button"
                                onClick={() => openConfirmDelete(file)}
                                className="inline-flex items-center gap-1 text-red-700 hover:text-red-900 whitespace-nowrap cursor-pointer"
                                title="Delete file"
                              >
                                <Trash2 className="w-3 h-3" />
                                Delete
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {/* Explicit Confirmation Modal for ALL Drive Mutations & Destructive Actions */}
      {pendingAction && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="drive-confirm-title"
        >
          <div className="bg-white border border-slate-200 rounded-lg max-w-md w-full p-6 space-y-5 shadow-lg">
            <div className="space-y-2">
              <h3 id="drive-confirm-title" className="text-base font-semibold text-slate-900">
                {pendingAction.type === 'delete'
                  ? 'Confirm Permanent Deletion'
                  : pendingAction.type === 'rename'
                  ? 'Confirm File Rename'
                  : 'Confirm Save to Google Drive'}
              </h3>

              {pendingAction.type === 'delete' && (
                <p className="text-sm text-slate-600 leading-relaxed">
                  Are you sure you want to permanently delete{' '}
                  <strong className="text-slate-900">&ldquo;{pendingAction.file.name}&rdquo;</strong>{' '}
                  from your Google Drive? This action cannot be undone.
                </p>
              )}

              {pendingAction.type === 'rename' && (
                <div className="space-y-2">
                  <p className="text-sm text-slate-600">
                    Update the file name for{' '}
                    <strong className="text-slate-900">&ldquo;{pendingAction.file.name}&rdquo;</strong>{' '}
                    in your Google Drive:
                  </p>
                  <input
                    type="text"
                    value={renameDraft}
                    onChange={(e) => setRenameDraft(e.target.value)}
                    className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                  />
                </div>
              )}

              {pendingAction.type === 'upload_pdf' && (
                <p className="text-sm text-slate-600 leading-relaxed">
                  Generate and upload the formatted A4 PDF dissertation{' '}
                  <strong className="text-slate-900">&ldquo;{pendingAction.fileName}&rdquo;</strong>{' '}
                  (including all 18 tables, 8 embedded figures, and live metrics) to your Google Drive?
                </p>
              )}

              {pendingAction.type === 'upload_gdoc' && (
                <p className="text-sm text-slate-600 leading-relaxed">
                  Create a new Google Doc named{' '}
                  <strong className="text-slate-900">&ldquo;{pendingAction.fileName}&rdquo;</strong>{' '}
                  in your Google Drive containing your full M.Sc. IT dissertation and all 8 embedded figures?
                </p>
              )}

              {pendingAction.type === 'upload_word' && (
                <p className="text-sm text-slate-600 leading-relaxed">
                  Upload Word dissertation{' '}
                  <strong className="text-slate-900">&ldquo;{pendingAction.fileName}&rdquo;</strong>{' '}
                  (with all 8 embedded figures) to your Google Drive?
                </p>
              )}

              {pendingAction.type === 'upload_csv' && (
                <p className="text-sm text-slate-600 leading-relaxed">
                  Upload CSV dataset{' '}
                  <strong className="text-slate-900">&ldquo;{pendingAction.fileName}&rdquo;</strong>{' '}
                  ({records.length} loan records) to your Google Drive?
                </p>
              )}
            </div>

            <div className="flex items-center justify-end gap-2.5 pt-2">
              <button
                type="button"
                disabled={busyAction}
                onClick={() => setPendingAction(null)}
                className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={busyAction || (pendingAction.type === 'rename' && !renameDraft.trim())}
                onClick={() => void executeConfirmedAction()}
                className={`px-4 py-2 text-xs font-medium text-white rounded-lg transition-colors cursor-pointer disabled:opacity-60 ${
                  pendingAction.type === 'delete'
                    ? 'bg-red-700 hover:bg-red-800'
                    : 'bg-blue-700 hover:bg-blue-800'
                }`}
              >
                {busyAction
                  ? 'Processing...'
                  : pendingAction.type === 'delete'
                  ? 'Delete Permanently'
                  : pendingAction.type === 'rename'
                  ? 'Confirm Rename'
                  : 'Confirm & Save'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
