import React, { useEffect, useState } from 'react';
import { User } from 'firebase/auth';
import {
  CheckCircle2,
  ExternalLink,
  FileText,
  Loader2,
  LogOut,
  X,
} from 'lucide-react';
import {
  getAccessToken,
  googleSignIn,
  googleSignOut,
  initGoogleAuth,
} from '../services/googleAuth';
import {
  DriveAuthExpiredError,
  uploadMultipartToDrive,
} from '../services/googleDriveApi';
import { GoogleSignInButton } from './GoogleSignInButton';

interface OpenInGoogleDocsModalProps {
  open: boolean;
  onClose: () => void;
}

const DOCX_ASSET_URL = '/FairLend_Research_Dissertation_Final.docx';
const DOCX_MIME =
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
const GOOGLE_DOC_MIME = 'application/vnd.google-apps.document';
const DEFAULT_DOC_TITLE = 'FairLend Research Dissertation — Final';

export const OpenInGoogleDocsModal: React.FC<OpenInGoogleDocsModalProps> = ({
  open,
  onClose,
}) => {
  const [user, setUser] = useState<User | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(() =>
    getAccessToken()
  );
  const [isLoggingIn, setIsLoggingIn] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [docTitle, setDocTitle] = useState(DEFAULT_DOC_TITLE);
  const [createdDoc, setCreatedDoc] = useState<{
    id: string;
    name: string;
    url: string;
  } | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    const unsubscribe = initGoogleAuth(
      (signedInUser, token) => {
        setUser(signedInUser);
        setAccessToken(token);
      },
      () => {
        setUser(null);
        setAccessToken(null);
      }
    );
    return unsubscribe;
  }, []);

  if (!open) return null;

  const handleSignIn = async () => {
    setIsLoggingIn(true);
    setErrorMessage(null);
    try {
      const result = await googleSignIn();
      setUser(result.user);
      setAccessToken(result.accessToken);
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Google sign-in was cancelled or failed. Please try again.'
      );
    } finally {
      setIsLoggingIn(false);
    }
  };

  const handleSignOut = async () => {
    setErrorMessage(null);
    setCreatedDoc(null);
    await googleSignOut();
    setUser(null);
    setAccessToken(null);
  };

  const handleConfirmCreateGoogleDoc = async () => {
    if (!accessToken) {
      setErrorMessage('Please sign in with Google first.');
      return;
    }

    const cleanTitle = docTitle.trim() || DEFAULT_DOC_TITLE;
    setIsUploading(true);
    setErrorMessage(null);

    try {
      const res = await fetch(DOCX_ASSET_URL, { cache: 'no-cache' });
      if (!res.ok) {
        throw new Error(
          `Could not load the dissertation file (HTTP ${res.status}).`
        );
      }
      const docxBlob = await res.blob();
      if (docxBlob.size < 10_000) {
        throw new Error(
          'Dissertation file appears empty or unavailable. Please refresh and try again.'
        );
      }

      const created = await uploadMultipartToDrive(accessToken, {
        fileName: cleanTitle,
        content: docxBlob,
        contentMimeType: DOCX_MIME,
        targetDriveMimeType: GOOGLE_DOC_MIME,
        description:
          'FairLend Research Dissertation (~50 pages, Cr. No. 216 format, 8 live screenshots and 7 architectural diagrams)',
      });

      const docUrl = created.id
        ? `https://docs.google.com/document/d/${encodeURIComponent(created.id)}/edit`
        : created.webViewLink || 'https://docs.google.com';

      setCreatedDoc({
        id: created.id,
        name: created.name || cleanTitle,
        url: docUrl,
      });
    } catch (err) {
      if (err instanceof DriveAuthExpiredError) {
        setAccessToken(null);
        setUser(null);
        setErrorMessage(err.message);
      } else {
        setErrorMessage(
          err instanceof Error
            ? err.message
            : 'Failed to create Google Doc in Google Drive.'
        );
      }
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="open-gdocs-modal-title"
    >
      <div className="bg-white border border-slate-200 rounded-xl max-w-lg w-full shadow-xl overflow-hidden">
        {/* Modal Header */}
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="w-8 h-8 rounded-lg bg-blue-50 text-blue-700 flex items-center justify-center shrink-0">
              <FileText className="w-4 h-4" />
            </span>
            <div className="min-w-0">
              <h2
                id="open-gdocs-modal-title"
                className="text-base font-semibold text-slate-900 truncate"
              >
                Open Dissertation in Google Docs
              </h2>
              <p className="text-xs text-slate-500 truncate">
                FairLend Research (~50 pages · 8 screenshots · 7 diagrams)
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={isUploading}
            className="p-1.5 text-slate-400 hover:text-slate-700 rounded-md transition-colors cursor-pointer disabled:opacity-50"
            aria-label="Close modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="px-6 py-5 space-y-5">
          {errorMessage && (
            <div className="px-3.5 py-2.5 text-xs text-red-800 bg-red-50 border border-red-200 rounded-lg leading-relaxed">
              {errorMessage}
            </div>
          )}

          {!user || !accessToken ? (
            <div className="space-y-4">
              <p className="text-sm text-slate-600 leading-relaxed">
                Sign in with your Google account to convert and open the
                50-page{' '}
                <span className="font-medium text-slate-900">
                  FairLend Research Dissertation
                </span>{' '}
                directly as an editable Google Doc in your Google Drive.
              </p>
              <div className="pt-1 flex items-center justify-between gap-3">
                <GoogleSignInButton
                  onClick={() => void handleSignIn()}
                  disabled={isLoggingIn}
                  label={isLoggingIn ? 'Signing in...' : 'Sign in with Google'}
                />
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          ) : createdDoc ? (
            <div className="space-y-4">
              <div className="p-4 bg-emerald-50 border border-emerald-200 rounded-lg flex items-start gap-3">
                <CheckCircle2 className="w-5 h-5 text-emerald-700 shrink-0 mt-0.5" />
                <div className="space-y-1 min-w-0">
                  <p className="text-sm font-semibold text-emerald-950">
                    Google Doc Ready
                  </p>
                  <p className="text-xs text-emerald-800 leading-relaxed">
                    <span className="font-medium">&ldquo;{createdDoc.name}&rdquo;</span>{' '}
                    has been created in your Google Drive with all tables,
                    diagrams, and screenshots preserved.
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <button
                  type="button"
                  onClick={() => setCreatedDoc(null)}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  Create Another Copy
                </button>
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={onClose}
                    className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer"
                  >
                    Close
                  </button>
                  <a
                    href={createdDoc.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap"
                  >
                    Open in Google Docs
                    <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Signed-in account summary */}
              <div className="px-3.5 py-2.5 bg-slate-50 border border-slate-200 rounded-lg flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-900 truncate">
                    {user.displayName || 'Google Account'}
                  </p>
                  <p className="text-[11px] text-slate-500 truncate">
                    {user.email}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void handleSignOut()}
                  disabled={isUploading}
                  className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer disabled:opacity-50 shrink-0"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  Sign out
                </button>
              </div>

              {/* Editable Google Doc title */}
              <div className="space-y-1.5">
                <label
                  htmlFor="gdoc-title-input"
                  className="block text-xs font-medium text-slate-700"
                >
                  Google Doc Title
                </label>
                <input
                  id="gdoc-title-input"
                  type="text"
                  value={docTitle}
                  onChange={(e) => setDocTitle(e.target.value)}
                  disabled={isUploading}
                  className="w-full px-3 py-2 text-sm text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600 disabled:opacity-60"
                />
              </div>

              {/* Explicit confirmation prompt */}
              <p className="text-xs text-slate-600 leading-relaxed">
                Confirm to upload and convert{' '}
                <span className="font-medium text-slate-900">
                  FairLend_Research_Dissertation_Final.docx
                </span>{' '}
                (1.33 MB) into a new editable Google Doc in your Google Drive.
              </p>

              {/* Confirmation actions */}
              <div className="flex items-center justify-end gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  disabled={isUploading}
                  className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => void handleConfirmCreateGoogleDoc()}
                  disabled={isUploading || !docTitle.trim()}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors cursor-pointer disabled:opacity-60"
                >
                  {isUploading ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      Converting to Google Doc...
                    </>
                  ) : (
                    <>
                      <FileText className="w-3.5 h-3.5" />
                      Confirm &amp; Create Google Doc
                    </>
                  )}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
