import React from 'react';
import {
  CheckCircle2,
  RefreshCw,
  Layers,
  Info,
  Package,
  Wine,
  Hammer,
  FileText,
  Boxes,
  Trash2,
  AlertTriangle,
} from 'lucide-react';
import { PredictionResult as PredictionResultType, WasteClass } from '../types';

interface PredictionResultProps {
  result: PredictionResultType | null;
  previewUrl: string | null;
  onReset: () => void;
  isClassifying: boolean;
}

interface CategoryMeta {
  label: string;
  binName: string;
  binColor: string;
  badgeBg: string;
  badgeText: string;
  barColor: string;
  icon: React.ElementType;
}

const CATEGORY_META: Record<WasteClass, CategoryMeta> = {
  cardboard: {
    label: 'Cardboard',
    binName: 'Recycling (Blue Bin)',
    binColor: 'border-amber-400 bg-amber-50 text-amber-800',
    badgeBg: 'bg-amber-100',
    badgeText: 'text-amber-800',
    barColor: 'bg-amber-500',
    icon: Boxes,
  },
  glass: {
    label: 'Glass',
    binName: 'Glass Recycling (Green Bin)',
    binColor: 'border-teal-400 bg-teal-50 text-teal-800',
    badgeBg: 'bg-teal-100',
    badgeText: 'text-teal-800',
    barColor: 'bg-teal-500',
    icon: Wine,
  },
  metal: {
    label: 'Metal',
    binName: 'Metal Recycling (Yellow Bin)',
    binColor: 'border-yellow-400 bg-yellow-50 text-yellow-800',
    badgeBg: 'bg-yellow-100',
    badgeText: 'text-yellow-800',
    barColor: 'bg-yellow-500',
    icon: Hammer,
  },
  paper: {
    label: 'Paper',
    binName: 'Paper & Card (Blue Bin)',
    binColor: 'border-blue-400 bg-blue-50 text-blue-800',
    badgeBg: 'bg-blue-100',
    badgeText: 'text-blue-800',
    barColor: 'bg-blue-500',
    icon: FileText,
  },
  plastic: {
    label: 'Plastic',
    binName: 'Clean Plastics (Blue Bin)',
    binColor: 'border-emerald-400 bg-emerald-50 text-emerald-800',
    badgeBg: 'bg-emerald-100',
    badgeText: 'text-emerald-800',
    barColor: 'bg-emerald-500',
    icon: Package,
  },
  trash: {
    label: 'General Trash',
    binName: 'Landfill Waste (Black Bin)',
    binColor: 'border-gray-400 bg-gray-100 text-gray-800',
    badgeBg: 'bg-gray-200',
    badgeText: 'text-gray-800',
    barColor: 'bg-gray-600',
    icon: Trash2,
  },
};

const ALL_CLASSES: WasteClass[] = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'];

export const PredictionResult: React.FC<PredictionResultProps> = ({
  result,
  previewUrl,
  onReset,
  isClassifying,
}) => {
  if (!result) {
    return (
      <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-xs flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-gray-900">AI Classification Result</h2>
              <p className="text-xs text-gray-500">Awaiting image upload and analysis</p>
            </div>
            <span className="text-xs bg-gray-100 text-gray-600 font-medium px-2.5 py-1 rounded-full">
              Idle
            </span>
          </div>

          <div className="py-12 text-center px-4">
            <div className="w-12 h-12 rounded-2xl bg-gray-50 text-gray-400 flex items-center justify-center mx-auto mb-3 border border-gray-100">
              <Layers className="w-6 h-6" />
            </div>
            <p className="text-sm font-semibold text-gray-700">No Classification Yet</p>
            <p className="text-xs text-gray-400 mt-1 max-w-sm mx-auto">
              Select or drop a waste item photo on the left, then click <strong>Classify Waste</strong> to run real-time PyTorch inference.
            </p>
          </div>
        </div>

        {/* Categories reference slots */}
        <div className="pt-4 border-t border-gray-100">
          <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider mb-2">
            6 Supported TrashNet Categories
          </div>
          <div className="grid grid-cols-3 gap-2">
            {ALL_CLASSES.map((cls) => {
              const meta = CATEGORY_META[cls];
              const Icon = meta.icon;
              return (
                <div
                  key={cls}
                  className="p-2 rounded-xl bg-gray-50 border border-gray-100 flex items-center gap-2 text-xs text-gray-600"
                >
                  <Icon className="w-3.5 h-3.5 text-gray-400 shrink-0" />
                  <span className="capitalize font-medium truncate">{meta.label}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  const meta = CATEGORY_META[result.predicted_class] || CATEGORY_META.trash;
  const WinningIcon = meta.icon;
  const confidencePercent = (result.confidence * 100).toFixed(1);

  return (
    <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-xs flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-semibold text-gray-900">AI Classification Result</h2>
            <p className="text-xs text-gray-500">Live output from MobileNetV2 neural network</p>
          </div>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
            Classified
          </span>
        </div>

        {/* Low Confidence / Ambiguity Warning */}
        {result.confidence < 0.50 && (
          <div className="mb-4 p-3 bg-amber-50 border border-amber-200 rounded-xl flex items-start gap-2.5 text-xs text-amber-900">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold">Low Confidence ({confidencePercent}%):</span>
              <p className="mt-0.5 text-amber-800 leading-relaxed">
                Background clutter, multiple objects, or complex lighting detected. Use <strong>"Focus Item (Auto-Crop)"</strong> in the upload box or take a closer photo for higher confidence.
              </p>
            </div>
          </div>
        )}

        {/* Primary Classification Showcase Card */}
        <div className={`p-4 rounded-xl border ${meta.binColor} mb-5 flex items-center justify-between gap-4`}>
          <div className="flex items-center gap-3.5">
            <div className="w-12 h-12 rounded-xl bg-white/80 shadow-2xs flex items-center justify-center shrink-0">
              <WinningIcon className="w-6 h-6 text-current" />
            </div>
            <div>
              <div className="text-[11px] uppercase tracking-wider font-semibold opacity-75">
                Recommended Disposal
              </div>
              <div className="text-xl font-bold tracking-tight capitalize">
                {meta.label}
              </div>
              <div className="text-xs font-medium mt-0.5 opacity-90">
                {meta.binName}
              </div>
            </div>
          </div>

          <div className="text-right shrink-0">
            <div className="text-[11px] uppercase tracking-wider font-semibold opacity-75">
              Confidence
            </div>
            <div className="text-2xl font-black tracking-tight">
              {confidencePercent}%
            </div>
          </div>
        </div>

        {/* Softmax Probability Distribution Chart */}
        <div className="space-y-2.5 mb-5">
          <div className="flex items-center justify-between text-[11px] font-semibold text-gray-500 uppercase tracking-wider">
            <span>Softmax Probability Distribution</span>
            <span>Estimated Confidence</span>
          </div>

          {ALL_CLASSES.map((cls) => {
            const prob = result.probabilities[cls] ?? 0;
            const pct = (prob * 100).toFixed(1);
            const isWinner = cls === result.predicted_class;
            const itemMeta = CATEGORY_META[cls];
            const ItemIcon = itemMeta.icon;

            return (
              <div key={cls} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2">
                    <ItemIcon className={`w-3.5 h-3.5 ${isWinner ? 'text-emerald-600' : 'text-gray-400'}`} />
                    <span className={`capitalize ${isWinner ? 'font-bold text-gray-900' : 'text-gray-600'}`}>
                      {itemMeta.label}
                    </span>
                    {isWinner && (
                      <span className="text-[10px] bg-emerald-100 text-emerald-800 font-semibold px-1.5 py-0.2 rounded-full">
                        Best Match
                      </span>
                    )}
                  </div>
                  <span className={`font-mono text-xs ${isWinner ? 'font-bold text-gray-900' : 'text-gray-500'}`}>
                    {pct}%
                  </span>
                </div>
                <div className="h-2 w-full bg-gray-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      isWinner ? itemMeta.barColor : 'bg-gray-300'
                    }`}
                    style={{ width: `${Math.max(2, prob * 100)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Explanatory Disclaimer */}
        <div className="p-3 bg-gray-50 rounded-xl border border-gray-200/80 flex items-start gap-2.5 text-[11px] text-gray-500 leading-relaxed">
          <Info className="w-4 h-4 text-gray-400 shrink-0 mt-0.5" />
          <span>
            <strong>Note on model confidence:</strong> Percentages reflect the neural network’s softmax probability distribution over the TrashNet categories, not an absolute guarantee. Always verify municipal recycling guidelines.
          </span>
        </div>
      </div>

      {/* Action Footer */}
      <div className="mt-5 pt-4 border-t border-gray-100 flex items-center justify-between">
        {previewUrl && (
          <div className="text-xs text-gray-500 flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            <span>Image analyzed</span>
          </div>
        )}
        <button
          type="button"
          onClick={onReset}
          disabled={isClassifying}
          className="ml-auto inline-flex items-center gap-1.5 px-4 py-2 rounded-xl border border-gray-200 bg-white hover:bg-gray-50 text-xs font-medium text-gray-700 shadow-2xs transition-colors cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5 text-gray-500" />
          <span>Classify Another Item</span>
        </button>
      </div>
    </div>
  );
};
