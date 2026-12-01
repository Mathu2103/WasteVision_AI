import React from 'react';
import {
  LayoutDashboard,
  ScanLine,
  Cpu,
  BarChart3,
  BookOpen,
  Recycle,
  Server,
  Activity,
  Layers,
} from 'lucide-react';
import { HealthResponse, ModelStatusResponse } from '../../types';

interface SidebarProps {
  health: HealthResponse;
  modelStatus: ModelStatusResponse;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  health,
  modelStatus,
  mobileOpen,
  onCloseMobile,
}) => {
  const isModelReady = modelStatus.status === 'ready';

  const navItems = [
    { name: 'Dashboard', icon: LayoutDashboard, active: true },
    { name: 'Classification', icon: ScanLine, active: false, badge: 'Active' },
    { name: 'Model Weights', icon: Cpu, active: false, badge: isModelReady ? 'MPS Ready' : 'Offline' },
    { name: 'History & Logs', icon: BarChart3, active: false, badge: 'SQLite' },
    { name: 'Documentation', icon: BookOpen, active: false },
  ];

  return (
    <>
      {/* Mobile backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 bg-gray-900/40 backdrop-blur-xs z-40 md:hidden"
          onClick={onCloseMobile}
        />
      )}

      <aside
        className={`fixed md:sticky top-0 left-0 z-50 h-screen w-64 bg-white border-r border-gray-200 flex flex-col justify-between transition-transform duration-200 ease-in-out md:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div>
          {/* Logo & Brand */}
          <div className="h-16 px-6 border-b border-gray-100 flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-emerald-600 flex items-center justify-center text-white shadow-xs">
              <Recycle className="w-5 h-5" />
            </div>
            <div>
              <span className="font-semibold text-gray-900 text-base tracking-tight block">
                WasteVision AI
              </span>
              <span className="text-[11px] font-medium text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded">
                v0.4.0 • Real Model Active
              </span>
            </div>
          </div>

          {/* Navigation */}
          <nav className="p-4 space-y-1">
            <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider px-3 mb-2">
              Workspace
            </div>
            {navItems.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.name}
                  type="button"
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                    item.active
                      ? 'bg-emerald-50 text-emerald-800'
                      : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <Icon className={`w-4 h-4 ${item.active ? 'text-emerald-600' : 'text-gray-400'}`} />
                    <span>{item.name}</span>
                  </div>
                  {item.badge && (
                    <span className="text-[10px] bg-gray-100 text-gray-500 font-medium px-1.5 py-0.5 rounded">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Runtime Status in Sidebar Footer */}
        <div className="p-4 border-t border-gray-100 bg-gray-50/70 m-3 rounded-xl space-y-2.5">
          <div className="text-[11px] font-semibold text-gray-500 uppercase tracking-wider flex items-center justify-between">
            <span>System State</span>
            <Activity className="w-3.5 h-3.5 text-gray-400" />
          </div>

          {/* Backend Health */}
          <div className="flex items-center justify-between text-xs">
            <span className="text-gray-600 flex items-center gap-1.5">
              <Server className="w-3.5 h-3.5 text-gray-400" /> FastAPI
            </span>
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium ${
                health.status === 'ok'
                  ? 'bg-emerald-100 text-emerald-800'
                  : health.status === 'loading'
                  ? 'bg-blue-100 text-blue-800'
                  : 'bg-rose-100 text-rose-800'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  health.status === 'ok'
                    ? 'bg-emerald-500 animate-pulse'
                    : health.status === 'loading'
                    ? 'bg-blue-500 animate-pulse'
                    : 'bg-rose-500'
                }`}
              />
              {health.status === 'ok'
                ? 'Online'
                : health.status === 'loading'
                ? 'Checking'
                : 'Offline'}
            </span>
          </div>

          {/* AI Model Readiness */}
          <div className="flex items-center justify-between text-xs">
            <span className="text-gray-600 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-gray-400" /> PyTorch CNN
            </span>
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium ${
                isModelReady
                  ? 'bg-emerald-100 text-emerald-800'
                  : modelStatus.status === 'loading'
                  ? 'bg-blue-100 text-blue-800'
                  : 'bg-amber-100 text-amber-800'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isModelReady ? 'bg-emerald-500' : 'bg-amber-500'
                }`}
              />
              {isModelReady
                ? `${modelStatus.device?.toUpperCase() || 'MPS'} Ready`
                : modelStatus.status === 'loading'
                ? 'Loading'
                : 'Offline'}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
};
