import React, { useState } from 'react';
import {
  History,
  Trash2,
  RefreshCw,
  AlertCircle,
  Loader2,
  Calendar,
  FileText,
} from 'lucide-react';
import { HistoryRecord, WasteClass } from '../types';

interface PredictionHistoryProps {
  history: HistoryRecord[];
  isLoading: boolean;
  errorMessage: string | null;
  onRefresh: () => void;
  onDeleteRecord: (id: number) => Promise<void>;
}

const CLASS_BADGES: Record<WasteClass, { label: string; badge: string }> = {
  cardboard: { label: 'Cardboard', badge: 'bg-amber-100 text-amber-800 border-amber-200' },
  glass: { label: 'Glass', badge: 'bg-teal-100 text-teal-800 border-teal-200' },
  metal: { label: 'Metal', badge: 'bg-yellow-100 text-yellow-800 border-yellow-200' },
  paper: { label: 'Paper', badge: 'bg-blue-100 text-blue-800 border-blue-200' },
  plastic: { label: 'Plastic', badge: 'bg-emerald-100 text-emerald-800 border-emerald-200' },
  trash: { label: 'Trash', badge: 'bg-gray-100 text-gray-800 border-gray-300' },
};

export const PredictionHistory: React.FC<PredictionHistoryProps> = ({
  history,
  isLoading,
  errorMessage,
  onRefresh,
  onDeleteRecord,
}) => {
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [recordToDelete, setRecordToDelete] = useState<HistoryRecord | null>(null);

  const formatTimestamp = (isoString: string): string => {
    try {
      const date = new Date(isoString);
      return date.toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return isoString;
    }
  };

  const handleConfirmDelete = async () => {
    if (!recordToDelete) return;
    const id = recordToDelete.id;
    setDeletingId(id);
    try {
      await onDeleteRecord(id);
    } finally {
      setDeletingId(null);
      setRecordToDelete(null);
    }
  };

  return (
    <>
      <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-xs">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-semibold text-gray-900">Classification Audit History</h2>
            <p className="text-xs text-gray-500">Persistent SQLite transaction log from backend</p>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs bg-gray-100 text-gray-600 font-medium px-2.5 py-1 rounded-full">
              {history.length} {history.length === 1 ? 'Record' : 'Records'}
            </span>
            <button
              type="button"
              onClick={onRefresh}
              disabled={isLoading}
              title="Refresh history"
              className="p-1.5 rounded-lg border border-gray-200 text-gray-500 hover:text-gray-800 hover:bg-gray-50 transition-colors cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin text-emerald-600' : ''}`} />
            </button>
          </div>
        </div>

        {/* Error Alert */}
        {errorMessage && (
          <div className="mb-4 p-3 bg-rose-50 border border-rose-200 rounded-xl flex items-center justify-between text-xs text-rose-800">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
              <span>{errorMessage}</span>
            </div>
            <button
              type="button"
              onClick={onRefresh}
              className="font-medium underline hover:text-rose-900 cursor-pointer"
            >
              Retry
            </button>
          </div>
        )}

        {/* Table / List View */}
        <div className="border border-gray-100 rounded-xl overflow-hidden">
          {/* Header Row */}
          <div className="bg-gray-50/80 px-4 py-2.5 border-b border-gray-100 grid grid-cols-12 text-[11px] font-semibold text-gray-500 uppercase tracking-wider">
            <span className="col-span-4 sm:col-span-4 flex items-center gap-1.5">
              <FileText className="w-3 h-3 text-gray-400" /> File Name
            </span>
            <span className="col-span-3 sm:col-span-3">Predicted Class</span>
            <span className="col-span-2 sm:col-span-2">Confidence</span>
            <span className="hidden sm:block sm:col-span-2 flex items-center gap-1.5">
              <Calendar className="w-3 h-3 text-gray-400" /> Timestamp
            </span>
            <span className="col-span-3 sm:col-span-1 text-right">Action</span>
          </div>

          {isLoading && history.length === 0 ? (
            <div className="py-12 text-center">
              <Loader2 className="w-6 h-6 animate-spin text-emerald-600 mx-auto mb-2" />
              <p className="text-xs text-gray-500">Loading history from SQLite...</p>
            </div>
          ) : history.length === 0 ? (
            <div className="py-12 text-center px-4">
              <div className="w-10 h-10 rounded-xl bg-gray-50 text-gray-400 flex items-center justify-center mx-auto mb-2.5 border border-gray-100">
                <History className="w-5 h-5" />
              </div>
              <p className="text-xs font-semibold text-gray-700">No predictions recorded yet</p>
              <p className="text-xs text-gray-400 mt-1 max-w-sm mx-auto">
                Once you classify waste items using the upload console above, records will automatically appear in this persistent audit trail.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-gray-100">
              {history.map((record) => {
                const badgeInfo = CLASS_BADGES[record.predicted_class] || {
                  label: record.predicted_class,
                  badge: 'bg-gray-100 text-gray-800 border-gray-200',
                };
                const isDeleting = deletingId === record.id;

                return (
                  <div
                    key={record.id}
                    className="px-4 py-3 grid grid-cols-12 items-center text-xs hover:bg-gray-50/70 transition-colors"
                  >
                    <div className="col-span-4 sm:col-span-4 truncate font-medium text-gray-800 pr-2">
                      <span title={record.filename}>{record.filename}</span>
                    </div>

                    <div className="col-span-3 sm:col-span-3">
                      <span
                        className={`inline-block px-2 py-0.5 rounded-full text-[11px] font-semibold border ${badgeInfo.badge}`}
                      >
                        {badgeInfo.label}
                      </span>
                    </div>

                    <div className="col-span-2 sm:col-span-2 font-mono text-gray-700">
                      {(record.confidence * 100).toFixed(1)}%
                    </div>

                    <div className="hidden sm:block sm:col-span-2 text-gray-400 text-[11px]">
                      {formatTimestamp(record.created_at)}
                    </div>

                    <div className="col-span-3 sm:col-span-1 text-right">
                      <button
                        type="button"
                        onClick={() => setRecordToDelete(record)}
                        disabled={isDeleting}
                        title="Delete record"
                        className="p-1 rounded-lg text-gray-400 hover:text-rose-600 hover:bg-rose-50 transition-colors cursor-pointer disabled:opacity-40"
                      >
                        {isDeleting ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-rose-500" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5" />
                        )}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Confirmation Modal */}
      {recordToDelete && (
        <div className="fixed inset-0 z-50 bg-gray-900/40 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-sm w-full p-6 shadow-xl border border-gray-100 animate-in fade-in zoom-in-95 duration-150">
            <div className="w-10 h-10 rounded-xl bg-rose-50 text-rose-600 flex items-center justify-center mb-3">
              <Trash2 className="w-5 h-5" />
            </div>
            <h3 className="text-sm font-semibold text-gray-900">Delete Prediction Record?</h3>
            <p className="text-xs text-gray-500 mt-1.5 leading-relaxed">
              Are you sure you want to delete the record for <strong>{recordToDelete.filename}</strong> (predicted as <em>{recordToDelete.predicted_class}</em>)? This action cannot be undone.
            </p>

            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setRecordToDelete(null)}
                className="px-3 py-1.5 rounded-lg border border-gray-200 text-xs font-medium text-gray-700 hover:bg-gray-50 transition-colors cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                className="px-3.5 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-medium transition-colors cursor-pointer shadow-xs"
              >
                Delete Record
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
