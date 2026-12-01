import React, { useRef, useState } from 'react';
import { UploadCloud, X, FileCheck, Sparkles, AlertCircle, Loader2, Crop, RotateCcw } from 'lucide-react';
import { UploadedFile } from '../types';

interface ImageUploaderProps {
  currentFile: UploadedFile | null;
  onSelectFile: (file: UploadedFile) => void;
  onClearFile: () => void;
  onClassify: () => void;
  isClassifying: boolean;
  modelReady: boolean;
  errorMessage: string | null;
}

const MAX_FILE_SIZE = 5 * 1024 * 1024; // 5 MB
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

export const ImageUploader: React.FC<ImageUploaderProps> = ({
  currentFile,
  onSelectFile,
  onClearFile,
  onClassify,
  isClassifying,
  modelReady,
  errorMessage,
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [originalFile, setOriginalFile] = useState<UploadedFile | null>(null);
  const [isFocused, setIsFocused] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const formatBytes = (bytes: number): string => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
  };

  const handleValidateAndProcess = (file: File) => {
    setLocalError(null);

    // 1. Format validation
    if (!ACCEPTED_TYPES.includes(file.type)) {
      setLocalError('Unsupported format. Please upload a JPEG, PNG, or WebP image.');
      return;
    }

    // 2. File size validation (5 MB limit)
    if (file.size > MAX_FILE_SIZE) {
      setLocalError(`File size exceeds 5 MB limit (${formatBytes(file.size)}).`);
      return;
    }

    if (file.size === 0) {
      setLocalError('Uploaded file is empty.');
      return;
    }

    // Clean up previous preview URL to prevent memory leaks
    if (currentFile?.previewUrl) {
      URL.revokeObjectURL(currentFile.previewUrl);
    }

    const previewUrl = URL.createObjectURL(file);
    const newUpload: UploadedFile = {
      file,
      previewUrl,
      name: file.name,
      sizeFormatted: formatBytes(file.size),
      sizeBytes: file.size,
    };
    setOriginalFile(newUpload);
    setIsFocused(false);
    onSelectFile(newUpload);
  };

  const handleToggleFocus = () => {
    if (!currentFile) return;

    if (isFocused && originalFile) {
      onSelectFile(originalFile);
      setIsFocused(false);
      return;
    }

    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      const ratio = 0.55; // focus on central 55% where the object sits
      const cw = img.naturalWidth * ratio;
      const ch = img.naturalHeight * ratio;
      const cx = (img.naturalWidth - cw) / 2;
      const cy = (img.naturalHeight - ch) / 2;

      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, cx, cy, cw, ch, 0, 0, cw, ch);

      canvas.toBlob(
        (blob) => {
          if (!blob) return;
          if (!originalFile) {
            setOriginalFile(currentFile);
          }
          const focusedFile = new File([blob], `focused_${currentFile.name}`, { type: 'image/jpeg' });
          const previewUrl = URL.createObjectURL(blob);
          onSelectFile({
            file: focusedFile,
            previewUrl,
            name: `focused_${currentFile.name}`,
            sizeFormatted: formatBytes(blob.size),
            sizeBytes: blob.size,
          });
          setIsFocused(true);
        },
        'image/jpeg',
        0.95
      );
    };
    img.src = currentFile.previewUrl;
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleValidateAndProcess(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleValidateAndProcess(e.target.files[0]);
    }
  };

  const activeError = localError || errorMessage;

  return (
    <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-xs flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-semibold text-gray-900">Waste Image Input</h2>
            <p className="text-xs text-gray-500">Upload an item to classify for recycling</p>
          </div>
          {currentFile && (
            <button
              type="button"
              onClick={onClearFile}
              disabled={isClassifying}
              className="text-xs text-rose-600 hover:text-rose-700 flex items-center gap-1 font-medium transition-colors disabled:opacity-50 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" /> Remove
            </button>
          )}
        </div>

        {/* Validation or API error alert */}
        {activeError && (
          <div className="mb-4 p-3 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-2.5 text-xs text-rose-800">
            <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            <span>{activeError}</span>
          </div>
        )}

        {!currentFile ? (
          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onClick={() => fileInputRef.current?.click()}
            className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-150 ${
              isDragging
                ? 'border-emerald-500 bg-emerald-50/50'
                : 'border-gray-300 hover:border-emerald-500 hover:bg-gray-50/70'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg, image/png, image/webp"
              className="hidden"
              onChange={handleInputChange}
            />
            <div className="mx-auto w-12 h-12 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center mb-3 shadow-2xs">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div className="text-sm font-semibold text-gray-800">
              Drag & drop waste image here, or click to browse
            </div>
            <p className="text-xs text-gray-500 mt-1">
              Supports JPEG, PNG, and WebP up to 5 MB
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="relative rounded-xl overflow-hidden border border-gray-200 bg-gray-900/5 aspect-video sm:aspect-auto sm:h-64 flex items-center justify-center">
              <img
                src={currentFile.previewUrl}
                alt="Selected waste item"
                className="max-h-64 w-full object-contain"
              />
            </div>

            <div className="flex items-center justify-between p-3 bg-gray-50 rounded-xl text-xs border border-gray-200">
              <div className="flex items-center gap-2 truncate">
                <FileCheck className="w-4 h-4 text-emerald-600 shrink-0" />
                <span className="font-medium text-gray-800 truncate">{currentFile.name}</span>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={handleToggleFocus}
                  disabled={isClassifying}
                  title="Crop out table & room clutter to focus strictly on the center object"
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer border ${
                    isFocused
                      ? 'bg-emerald-100 text-emerald-800 border-emerald-300 hover:bg-emerald-200'
                      : 'bg-white text-gray-700 border-gray-300 hover:bg-gray-100 hover:text-emerald-700 shadow-2xs'
                  }`}
                >
                  {isFocused ? (
                    <>
                      <RotateCcw className="w-3 h-3 text-emerald-700" />
                      <span>Full Photo</span>
                    </>
                  ) : (
                    <>
                      <Crop className="w-3 h-3 text-emerald-600" />
                      <span>Focus on Item (Auto-Crop)</span>
                    </>
                  )}
                </button>
                <span className="text-gray-500 font-mono">{currentFile.sizeFormatted}</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Action Footer: Classify Waste button */}
      <div className="mt-6 pt-4 border-t border-gray-100 flex items-center justify-between gap-3">
        <div className="text-[11px] text-gray-500">
          {!modelReady ? (
            <span className="text-amber-600 font-medium flex items-center gap-1">
              <AlertCircle className="w-3.5 h-3.5" /> AI model not loaded
            </span>
          ) : (
            <span>Ready for inference</span>
          )}
        </div>

        <button
          type="button"
          onClick={onClassify}
          disabled={!currentFile || isClassifying || !modelReady}
          className={`px-5 py-2.5 rounded-xl font-medium text-xs flex items-center gap-2 shadow-xs transition-all cursor-pointer ${
            !currentFile || isClassifying || !modelReady
              ? 'bg-gray-100 text-gray-400 cursor-not-allowed border border-gray-200'
              : 'bg-emerald-600 hover:bg-emerald-700 active:scale-98 text-white shadow-emerald-600/20'
          }`}
        >
          {isClassifying ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin text-white" />
              <span>Analyzing Image...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4 text-emerald-200" />
              <span>Classify Waste</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
};
