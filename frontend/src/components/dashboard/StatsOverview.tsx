import React from 'react';
import { Server, Cpu, Database, History, CheckCircle2, AlertTriangle, Layers } from 'lucide-react';
import { HealthResponse, ModelStatusResponse } from '../../types';

interface StatsOverviewProps {
  health: HealthResponse;
  modelStatus: ModelStatusResponse;
  historyCount: number;
}

export const StatsOverview: React.FC<StatsOverviewProps> = ({
  health,
  modelStatus,
  historyCount,
}) => {
  const isModelReady = modelStatus.status === 'ready';

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      {/* 1. FastAPI Connectivity */}
      <div className="bg-white rounded-2xl border border-gray-200 p-5 shadow-xs hover:shadow-sm transition-shadow">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">FastAPI Backend</span>
          <div className="w-8 h-8 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center">
            <Server className="w-4 h-4" />
          </div>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-bold text-gray-900">
            {health.status === 'ok' ? 'Connected' : health.status === 'loading' ? 'Checking...' : 'Disconnected'}
          </span>
        </div>
        <div className="mt-2 flex items-center gap-1.5 text-xs">
          {health.status === 'ok' ? (
            <>
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
              <span className="text-emerald-700 font-medium">GET /api/health ({health.latency}ms)</span>
            </>
          ) : (
            <>
              <AlertTriangle className="w-3.5 h-3.5 text-rose-500 shrink-0" />
              <span className="text-rose-600 font-medium truncate">
                {health.message || 'Server unreachable'}
              </span>
            </>
          )}
        </div>
      </div>

      {/* 2. AI Model State */}
      <div className="bg-white rounded-2xl border border-gray-200 p-5 shadow-xs hover:shadow-sm transition-shadow">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">PyTorch Model</span>
          <div className={`w-8 h-8 rounded-xl flex items-center justify-center ${
            isModelReady ? 'bg-emerald-50 text-emerald-600' : 'bg-amber-50 text-amber-600'
          }`}>
            <Cpu className="w-4 h-4" />
          </div>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-bold text-gray-900">
            {isModelReady ? 'Ready' : modelStatus.status === 'loading' ? 'Loading...' : 'Unavailable'}
          </span>
        </div>
        <div className="mt-2 flex items-center gap-1.5 text-xs">
          {isModelReady ? (
            <>
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse shrink-0" />
              <span className="text-emerald-700 font-medium truncate">
                {modelStatus.model_name || 'WasteCNN'} ({modelStatus.device?.toUpperCase() || 'MPS'})
              </span>
            </>
          ) : (
            <>
              <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
              <span className="text-amber-700 font-medium truncate">
                {modelStatus.message || 'Model weights not loaded'}
              </span>
            </>
          )}
        </div>
      </div>

      {/* 3. Classification History */}
      <div className="bg-white rounded-2xl border border-gray-200 p-5 shadow-xs hover:shadow-sm transition-shadow">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">SQLite History</span>
          <div className="w-8 h-8 rounded-xl bg-blue-50 text-blue-600 flex items-center justify-center">
            <History className="w-4 h-4" />
          </div>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-bold text-gray-900">
            {historyCount} {historyCount === 1 ? 'Record' : 'Records'}
          </span>
        </div>
        <div className="mt-2 flex items-center gap-1.5 text-xs text-blue-700 font-medium">
          <Database className="w-3.5 h-3.5 shrink-0" />
          <span>Local Audit Persistence</span>
        </div>
      </div>

      {/* 4. Target Categories */}
      <div className="bg-white rounded-2xl border border-gray-200 p-5 shadow-xs hover:shadow-sm transition-shadow">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Categories</span>
          <div className="w-8 h-8 rounded-xl bg-purple-50 text-purple-600 flex items-center justify-center">
            <Layers className="w-4 h-4" />
          </div>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-bold text-gray-900">6 Classes</span>
        </div>
        <div className="mt-2 text-xs text-gray-500 truncate">
          Cardboard, Glass, Metal, Paper, Plastic, Trash
        </div>
      </div>
    </div>
  );
};
