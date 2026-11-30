import React, { useMemo, useState } from 'react';
import {
  BarChart3,
  Database,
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
} from './ml/types';
import { generateLoanDataset, summarizeDataset } from './ml/dataset';
import { stratifiedTrainTestSplit } from './ml/models';
import { runFullExperimentSuite } from './ml/fairness';
import { OverviewModelLab } from './components/OverviewModelLab';
import { BiasAuditView } from './components/BiasAuditView';
import { LoanPredictorView } from './components/LoanPredictorView';
import { DatasetExplorerView } from './components/DatasetExplorerView';

type TabId = 'predictor' | 'bias' | 'overview' | 'dataset';

interface NavItem {
  id: TabId;
  label: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  {
    id: 'predictor',
    label: 'Loan Predictor',
    subtitle: 'Scoring & counterfactuals',
    icon: SlidersHorizontal,
  },
  {
    id: 'bias',
    label: 'Bias Audit',
    subtitle: 'Fairness metrics & mitigation',
    icon: Scale,
  },
  {
    id: 'overview',
    label: 'Model Lab',
    subtitle: 'ROC curves & benchmarks',
    icon: BarChart3,
  },
  {
    id: 'dataset',
    label: 'Dataset & CSV',
    subtitle: 'Records & custom import',
    icon: Database,
  },
];

const TAB_TITLES: Record<TabId, string> = {
  predictor: 'Loan Predictor & Counterfactuals',
  bias: 'Bias Audit & Mitigation',
  overview: 'Model Lab & Overview',
  dataset: 'Dataset Explorer & CSV Import',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('predictor');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasetPreset, setDatasetPreset] = useState<DatasetPreset>('historical');
  const [customRecords, setCustomRecords] = useState<{ records: LoanRecord[]; name: string } | null>(
    null
  );
  const [activeModelId, setActiveModelId] = useState<ModelId>('logistic_regression');
  const [activeAttribute, setActiveAttribute] = useState<SensitiveAttribute>('gender');
  const [activeMitigation, setActiveMitigation] =
    useState<MitigationStrategy>('threshold_optimization');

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

  const renderNavItems = () => (
    <div className="space-y-1.5">
      <p className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        Workspace
      </p>
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = activeTab === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => handleNavClick(item.id)}
            className={`group relative w-full flex items-start gap-3 px-3.5 py-2.5 text-left rounded-lg transition-colors cursor-pointer ${
              active
                ? 'bg-blue-50/90 text-blue-900'
                : 'text-slate-600 hover:bg-slate-100/80 hover:text-slate-900'
            }`}
          >
            {active && (
              <span
                className="absolute left-0 top-2 bottom-2 w-0.5 bg-blue-700 rounded-r"
                aria-hidden="true"
              />
            )}
            <Icon
              className={`w-4 h-4 mt-0.5 shrink-0 transition-colors ${
                active ? 'text-blue-700' : 'text-slate-400 group-hover:text-slate-600'
              }`}
            />
            <span className="min-w-0">
              <span
                className={`block text-sm leading-tight whitespace-nowrap ${
                  active ? 'font-semibold text-blue-900' : 'font-medium text-slate-700'
                }`}
              >
                {item.label}
              </span>
              <span
                className={`block text-[11px] leading-snug mt-0.5 truncate ${
                  active ? 'text-blue-700/80' : 'text-slate-500'
                }`}
              >
                {item.subtitle}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar Navigation */}
      <aside className="no-print hidden md:flex md:flex-col w-64 shrink-0 bg-white border-r border-slate-200 sticky top-0 h-screen">
        <div className="h-16 px-5 flex items-center border-b border-slate-200">
          <button
            type="button"
            onClick={() => handleNavClick('predictor')}
            className="flex items-center gap-2.5 text-left whitespace-nowrap shrink-0 cursor-pointer"
          >
            <span className="w-7 h-7 rounded-md bg-blue-700 text-white text-xs font-bold flex items-center justify-center shrink-0">
              FL
            </span>
            <span>
              <span className="block text-sm font-bold tracking-tight text-slate-900 leading-none">
                FairLend Research
              </span>
              <span className="block text-[11px] text-slate-500 mt-0.5 leading-none">
                Credit &amp; Fairness Studio
              </span>
            </span>
          </button>
        </div>

        <nav className="flex-1 px-3 py-5 overflow-y-auto" aria-label="Research Modules">
          {renderNavItems()}
        </nav>

        <div className="p-4 border-t border-slate-200 space-y-2.5 bg-slate-50/60">
          <div className="text-[11px] text-slate-500 space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span>Active Model</span>
              <span className="font-medium text-slate-800 truncate">
                {experiment.activeBaselineEval.modelName.replace(' Regression', ' Reg')}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span>Records</span>
              <span className="font-mono tabular-nums font-medium text-slate-800">
                {summary.totalRecords}
              </span>
            </div>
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
          <aside className="relative w-64 max-w-[82vw] bg-white h-full flex flex-col border-r border-slate-200 z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <div className="flex items-center gap-2.5">
                <span className="w-7 h-7 rounded-md bg-blue-700 text-white text-xs font-bold flex items-center justify-center shrink-0">
                  FL
                </span>
                <span className="text-sm font-bold tracking-tight text-slate-900">
                  FairLend Research
                </span>
              </div>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-2 text-slate-500 hover:text-slate-900 cursor-pointer"
                aria-label="Close navigation menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-5 overflow-y-auto">{renderNavItems()}</nav>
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
                FairLend Research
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
            {activeTab === 'predictor' ? 'Inspect Bias Audit' : 'Open Loan Predictor'}
          </button>
        </header>

        {/* Active Workspace View */}
        <main className="flex-1 px-4 sm:px-8 py-8 max-w-[1320px] w-full mx-auto">
          {activeTab === 'predictor' && (
            <LoanPredictorView
              experiment={experiment}
              activeAttribute={activeAttribute}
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

          {activeTab === 'dataset' && (
            <DatasetExplorerView
              records={records}
              summary={summary}
              isCustomDataset={Boolean(customRecords)}
              onUploadCustomDataset={handleUploadCustomDataset}
              onResetDefaultDataset={() => setCustomRecords(null)}
            />
          )}
        </main>
      </div>
    </div>
  );
}
