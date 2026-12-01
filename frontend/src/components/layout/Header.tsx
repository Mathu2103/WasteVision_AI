import React from 'react';
import { Menu, RefreshCw, Sparkles, Terminal } from 'lucide-react';
import { HealthResponse } from '../../types';

interface HeaderProps {
  health: HealthResponse;
  device?: string | null;
  onRefreshHealth: () => void;
  onToggleMobileMenu: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  health,
  device = 'mps',
  onRefreshHealth,
  onToggleMobileMenu,
}) => {
  return (
    <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-gray-200 px-4 sm:px-6 py-3.5 flex items-center justify-between">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onToggleMobileMenu}
          className="p-1.5 rounded-lg text-gray-500 hover:bg-gray-100 md:hidden cursor-pointer"
          aria-label="Toggle Navigation"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div>
          <h1 className="text-base sm:text-lg font-bold text-gray-900 tracking-tight flex items-center gap-2">
            AI Waste Classification Console
            <span className="hidden sm:inline-flex items-center gap-1 text-[11px] font-semibold bg-emerald-100 text-emerald-800 px-2 py-0.5 rounded-full">
              <Sparkles className="w-3 h-3 text-emerald-600" /> Phase 4 Production
            </span>
          </h1>
          <p className="text-xs text-gray-500 hidden sm:block">
            TrashNet 6-Class Neural Network • Real-time Hardware Inference & SQLite History
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <div className="hidden lg:flex items-center gap-2 px-2.5 py-1 rounded-lg bg-gray-100 text-gray-700 text-xs font-mono">
          <Terminal className="w-3.5 h-3.5 text-gray-500" />
          <span>PyTorch {(device || 'mps').toUpperCase()} Active</span>
        </div>

        <button
          type="button"
          onClick={onRefreshHealth}
          disabled={health.status === 'loading'}
          className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-xl border border-gray-200 bg-white hover:bg-gray-50 text-gray-700 shadow-2xs transition-colors cursor-pointer disabled:opacity-60"
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${health.status === 'loading' ? 'animate-spin text-emerald-600' : 'text-gray-500'}`}
          />
          <span className="hidden sm:inline">Refresh Sync</span>
        </button>
      </div>
    </header>
  );
};
