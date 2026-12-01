import React, { useState, useEffect, useCallback } from 'react';
import { Sidebar } from '../components/layout/Sidebar';
import { Header } from '../components/layout/Header';
import { StatsOverview } from '../components/dashboard/StatsOverview';
import { ImageUploader } from '../components/ImageUploader';
import { PredictionResult } from '../components/PredictionResult';
import { PredictionHistory } from '../components/PredictionHistory';
import {
  checkBackendHealth,
  getModelStatus,
  predictWaste,
  getPredictionHistory,
  deletePredictionRecord,
} from '../services/api';
import {
  HealthResponse,
  ModelStatusResponse,
  PredictionResult as PredictionResultType,
  HistoryRecord,
  UploadedFile,
} from '../types';

export const DashboardPage: React.FC = () => {
  // 1. System state
  const [health, setHealth] = useState<HealthResponse>({ status: 'loading' });
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse>({
    status: 'loading',
    checkpoint_loaded: false,
  });

  // 2. Interactive upload & classification state
  const [selectedFile, setSelectedFile] = useState<UploadedFile | null>(null);
  const [predictionResult, setPredictionResult] = useState<PredictionResultType | null>(null);
  const [isClassifying, setIsClassifying] = useState<boolean>(false);
  const [classificationError, setClassificationError] = useState<string | null>(null);

  // 3. SQLite History state
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [isHistoryLoading, setIsHistoryLoading] = useState<boolean>(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  // 4. Responsive layout
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);

  // Synchronize health and model status
  const fetchSystemStatus = useCallback(async () => {
    try {
      const [healthData, modelData] = await Promise.all([
        checkBackendHealth(),
        getModelStatus(),
      ]);
      setHealth(healthData);
      setModelStatus(modelData);
    } catch {
      setHealth((prev) => ({ ...prev, status: 'error' }));
      setModelStatus((prev) => ({ ...prev, status: 'error' }));
    }
  }, []);

  // Fetch prediction history from SQLite
  const fetchHistory = useCallback(async () => {
    setIsHistoryLoading(true);
    setHistoryError(null);
    try {
      const records = await getPredictionHistory(20);
      setHistory(records);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to fetch history';
      setHistoryError(msg);
    } finally {
      setIsHistoryLoading(false);
    }
  }, []);

  // Initial load & periodic health synchronization
  useEffect(() => {
    fetchSystemStatus();
    fetchHistory();

    const intervalId = setInterval(fetchSystemStatus, 15000);
    return () => clearInterval(intervalId);
  }, [fetchSystemStatus, fetchHistory]);

  const handleSelectFile = (file: UploadedFile) => {
    setSelectedFile(file);
    setPredictionResult(null);
    setClassificationError(null);
  };

  const handleClearFile = () => {
    if (selectedFile?.previewUrl) {
      URL.revokeObjectURL(selectedFile.previewUrl);
    }
    setSelectedFile(null);
    setPredictionResult(null);
    setClassificationError(null);
  };

  const handleClassifyWaste = async () => {
    if (!selectedFile) return;

    if (modelStatus.status !== 'ready') {
      setClassificationError('AI model is not ready for inference. Please check server logs.');
      return;
    }

    setIsClassifying(true);
    setClassificationError(null);

    try {
      const result = await predictWaste(selectedFile.file);
      setPredictionResult(result);
      // Immediately refresh prediction history from SQLite
      fetchHistory();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Classification request failed';
      setClassificationError(msg);
    } finally {
      setIsClassifying(false);
    }
  };

  const handleDeleteHistoryRecord = async (id: number) => {
    try {
      await deletePredictionRecord(id);
      // Update local state and re-sync
      setHistory((prev) => prev.filter((r) => r.id !== id));
      fetchHistory();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to delete record';
      setHistoryError(msg);
    }
  };

  const isModelReady = modelStatus.status === 'ready';

  return (
    <div className="min-h-screen bg-gray-50 flex">
      {/* Sidebar Navigation */}
      <Sidebar
        health={health}
        modelStatus={modelStatus}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      {/* Main App Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        <Header
          health={health}
          device={modelStatus.device}
          onRefreshHealth={() => {
            fetchSystemStatus();
            fetchHistory();
          }}
          onToggleMobileMenu={() => setMobileMenuOpen(!mobileMenuOpen)}
        />

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto space-y-6">
          {/* Top Metrics Cards */}
          <StatsOverview
            health={health}
            modelStatus={modelStatus}
            historyCount={history.length}
          />

          {/* Core Interactive Section: Upload & Real Inference Output */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
            <ImageUploader
              currentFile={selectedFile}
              onSelectFile={handleSelectFile}
              onClearFile={handleClearFile}
              onClassify={handleClassifyWaste}
              isClassifying={isClassifying}
              modelReady={isModelReady}
              errorMessage={classificationError}
            />

            <PredictionResult
              result={predictionResult}
              previewUrl={selectedFile?.previewUrl || null}
              onReset={handleClearFile}
              isClassifying={isClassifying}
            />
          </div>

          {/* SQLite Persistent Classification History */}
          <PredictionHistory
            history={history}
            isLoading={isHistoryLoading}
            errorMessage={historyError}
            onRefresh={fetchHistory}
            onDeleteRecord={handleDeleteHistoryRecord}
          />
        </main>
      </div>
    </div>
  );
};
