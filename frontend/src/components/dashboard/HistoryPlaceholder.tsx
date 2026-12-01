import React from 'react';
import { History } from 'lucide-react';

export const HistoryPlaceholder: React.FC = () => {
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-2xs">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold text-gray-900">Prediction History Log</h2>
          <p className="text-xs text-gray-500">Persistent classification audit trail (SQLite integration)</p>
        </div>
        <span className="text-xs bg-gray-100 text-gray-600 font-medium px-2.5 py-1 rounded-full">
          0 Records
        </span>
      </div>

      <div className="border border-gray-100 rounded-lg overflow-hidden">
        <div className="bg-gray-50 px-4 py-2.5 border-b border-gray-100 grid grid-cols-5 text-[11px] font-semibold text-gray-500 uppercase tracking-wider">
          <span className="col-span-2">Item / File</span>
          <span>Predicted Class</span>
          <span>Confidence</span>
          <span>Timestamp</span>
        </div>

        <div className="py-10 text-center px-4">
          <div className="w-10 h-10 rounded-full bg-gray-100 text-gray-400 flex items-center justify-center mx-auto mb-2.5">
            <History className="w-5 h-5" />
          </div>
          <p className="text-xs font-medium text-gray-700">No predictions recorded yet</p>
          <p className="text-xs text-gray-400 mt-1 max-w-sm mx-auto">
            Once image inference is activated and the SQLite persistence layer is wired in Phase 3,
            all classification logs, inference latencies, and bounding metadata will appear here.
          </p>
        </div>
      </div>
    </div>
  );
};
