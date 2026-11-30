import React, { useEffect, useMemo, useState } from 'react';
import { User } from 'firebase/auth';
import {
  BarChart3,
  Database,
  HardDrive,
  Menu,
  Scale,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {
  DatasetPreset,
  LoanRecord,
  MitigationStrategy,
  ModelId,
  SensitiveAttribute,
  StudentReportMeta,
} from './ml/types';
import { generateLoanDataset, summarizeDataset } from './ml/dataset';
import { stratifiedTrainTestSplit } from './ml/models';
import { runFullExperimentSuite } from './ml/fairness';
import { DEFAULT_STUDENT_META } from './utils/documentExport';
import {
  clearCachedAccessToken,
  googleSignIn,
  googleSignOut,
  initGoogleAuth,
} from './services/googleAuth';
import { OverviewModelLab } from './components/OverviewModelLab';
import { BiasAuditView } from './components/BiasAuditView';
import { LoanPredictorView } from './components/LoanPredictorView';
import { DatasetExplorerView } from './components/DatasetExplorerView';
import { GoogleDriveView } from './components/GoogleDriveView';
import { GoogleSignInButton } from './components/GoogleSignInButton';

type TabId = 'overview' | 'bias' | 'predictor' | 'dataset' | 'drive';

const NAV_ITEMS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Model Lab', icon: BarChart3 },
  { id: 'bias', label: 'Bias Audit', icon: Scale },
  { id: 'predictor', label: 'Loan Predictor', icon: SlidersHorizontal },
  { id: 'dataset', label: 'Dataset & CSV', icon: Database },
  { id: 'drive', label: 'Google Drive', icon: HardDrive },
];

const TAB_TITLES: Record<TabId, string> = {
  overview: 'Model Lab & Overview',
  bias: 'Bias Audit & Mitigation',
  predictor: 'Loan Predictor & Counterfactuals',
  dataset: 'Dataset Explorer & CSV Import',
  drive: 'Google Drive Repository',
};

const STORAGE_KEY_META = 'fairlend_mscit_report_meta_v1';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasetPreset, setDatasetPreset] = useState<DatasetPreset>('historical');
  const [customRecords, setCustomRecords] = useState<{ records: LoanRecord[]; name: string } | null>(
    null
  );
  const [activeModelId, setActiveModelId] = useState<ModelId>('logistic_regression');
  const [activeAttribute, setActiveAttribute] = useState<SensitiveAttribute>('gender');
  const [activeMitigation, setActiveMitigation] =
    useState<MitigationStrategy>('threshold_optimization');

  // Google Workspace Auth state (access token held strictly in memory)
  const [googleUser, setGoogleUser] = useState<User | null>(null);
  const [driveAccessToken, setDriveAccessToken] = useState<string | null>(null);
  const [isLoggingIn, setIsLoggingIn] = useState(false);

  const [reportMeta] = useState<StudentReportMeta>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY_META);
      if (saved) {
        return { ...DEFAULT_STUDENT_META, ...JSON.parse(saved) };
      }
    } catch {
      // Ignore storage read errors in restricted iframes
    }
    return DEFAULT_STUDENT_META;
  });

  useEffect(() => {
    const unsubscribe = initGoogleAuth(
      (user, token) => {
        setGoogleUser(user);
        setDriveAccessToken(token);
      },
      () => {
        setGoogleUser(null);
        setDriveAccessToken(null);
      }
    );
    return () => unsubscribe();
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_META, JSON.stringify(reportMeta));
    } catch {
      // Ignore storage write errors
    }
  }, [reportMeta]);

  const handleGoogleSignIn = async () => {
    setIsLoggingIn(true);
    try {
      const result = await googleSignIn();
      setGoogleUser(result.user);
      setDriveAccessToken(result.accessToken);
    } catch (err) {
      console.error('Google Sign-In failed:', err);
    } finally {
      setIsLoggingIn(false);
    }
  };

  const handleGoogleSignOut = async () => {
    await googleSignOut();
    setGoogleUser(null);
    setDriveAccessToken(null);
  };

  const handleAuthExpired = () => {
    clearCachedAccessToken();
    setDriveAccessToken(null);
  };

  const records = useMemo(() => {
    if (customRecords) return customRecords.records;
    return generateLoanDataset(datasetPreset, 614);
  }, [datasetPreset, customRecords]);

  const datasetSourceLabel = useMemo(() => {
    if (customRecords) return customRecords.name;
    if (datasetPreset === 'severe') return 'Severe Historical Redlining Benchmark (n=614)';
    if (datasetPreset === 'balanced') return 'Balanced Control Lending Benchmark (n=614)';
    return 'Indian Retail Banking Loan Benchmark (n=614)';
  }, [datasetPreset, customRecords]);

  const { train, test } = useMemo(() => stratifiedTrainTestSplit(records, 0.2), [records]);

  const summary = useMemo(
    () => summarizeDataset(records, train.length, test.length, datasetSourceLabel),
    [records, train.length, test.length, datasetSourceLabel]
  );

  const experiment = useMemo(
    () =>
      runFullExperimentSuite(train, test, activeModelId, activeAttribute, activeMitigation),
    [train, test, activeModelId, activeAttribute, activeMitigation]
  );

  const handleSelectPreset = (preset: DatasetPreset) => {
    setCustomRecords(null);
    setDatasetPreset(preset);
  };

  const handleUploadCustomDataset = (uploaded: LoanRecord[], filename: string) => {
    setCustomRecords({ records: uploaded, name: filename });
  };

  const handlePrimaryTopAction = () => {
    const nextTab: TabId = activeTab === 'predictor' ? 'bias' : 'predictor';
    setActiveTab(nextTab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNavClick = (tab: TabId) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar Navigation */}
      <aside className="no-print hidden md:flex md:flex-col w-64 shrink-0 bg-white border-r border-slate-200 sticky top-0 h-screen">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <button
            type="button"
            onClick={() => handleNavClick('overview')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            FairLend Research
          </button>
        </div>

        <nav className="flex-1 p-4 space-y-1" aria-label="Research Modules">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavClick(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-blue-50 text-blue-800'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-400'}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 space-y-3">
          {googleUser && driveAccessToken ? (
            <div className="space-y-1.5">
              <p className="text-xs font-medium text-slate-800 truncate">
                {googleUser.displayName || googleUser.email}
              </p>
              <button
                type="button"
                onClick={() => handleNavClick('drive')}
                className="text-xs text-blue-700 hover:underline cursor-pointer"
              >
                Google Drive Connected
              </button>
            </div>
          ) : (
            <GoogleSignInButton
              onClick={() => void handleGoogleSignIn()}
              disabled={isLoggingIn}
              label={isLoggingIn ? 'Signing in...' : 'Sign in with Google'}
            />
          )}
          <div className="text-xs text-slate-500 pt-1">
            <p className="font-medium text-slate-700">M.Sc. IT · Semester III</p>
            <p>University of Mumbai Research Project</p>
          </div>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="no-print fixed inset-0 z-50 md:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full flex flex-col border-r border-slate-200 z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="text-base font-bold tracking-tight text-slate-900">
                FairLend Research
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-2 text-slate-500 hover:text-slate-900 cursor-pointer"
                aria-label="Close navigation menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavClick(item.id)}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors cursor-pointer ${
                      active
                        ? 'bg-blue-50 text-blue-800'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-400'}`} />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb on left + 1 Primary Action on right */}
        <header className="no-print h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-6 sticky top-0 z-30">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="md:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 cursor-pointer"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-500 hidden sm:inline whitespace-nowrap">
                Research Project
              </span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="font-semibold text-slate-900 truncate">
                {TAB_TITLES[activeTab]}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={handlePrimaryTopAction}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {activeTab === 'predictor' ? 'Inspect Bias Audit' : 'Evaluate Applicant'}
          </button>
        </header>

        {/* Active Workspace View */}
        <main className="flex-1 px-4 sm:px-8 py-8 max-w-[1320px] w-full mx-auto">
          {activeTab === 'overview' && (
            <OverviewModelLab
              datasetPreset={datasetPreset}
              isCustomDataset={Boolean(customRecords)}
              onChangePreset={handleSelectPreset}
              activeModelId={activeModelId}
              onSelectModel={setActiveModelId}
              activeAttribute={activeAttribute}
              onSelectAttribute={setActiveAttribute}
              summary={summary}
              experiment={experiment}
              onNavigate={handleNavClick}
            />
          )}

          {activeTab === 'bias' && (
            <BiasAuditView
              activeModelId={activeModelId}
              onSelectModel={setActiveModelId}
              activeAttribute={activeAttribute}
              onSelectAttribute={setActiveAttribute}
              activeMitigation={activeMitigation}
              onSelectMitigation={setActiveMitigation}
              experiment={experiment}
            />
          )}

          {activeTab === 'predictor' && (
            <LoanPredictorView
              experiment={experiment}
              activeAttribute={activeAttribute}
            />
          )}

          {activeTab === 'dataset' && (
            <DatasetExplorerView
              records={records}
              summary={summary}
              isCustomDataset={Boolean(customRecords)}
              onUploadCustomDataset={handleUploadCustomDataset}
              onResetDefaultDataset={() => setCustomRecords(null)}
            />
          )}

          {activeTab === 'drive' && (
            <GoogleDriveView
              user={googleUser}
              accessToken={driveAccessToken}
              isLoggingIn={isLoggingIn}
              onSignIn={handleGoogleSignIn}
              onSignOut={handleGoogleSignOut}
              onAuthExpired={handleAuthExpired}
              records={records}
              summary={summary}
              experiment={experiment}
              activeAttribute={activeAttribute}
              reportMeta={reportMeta}
              onLoadDriveDataset={handleUploadCustomDataset}
            />
          )}
        </main>
      </div>
    </div>
  );
}
