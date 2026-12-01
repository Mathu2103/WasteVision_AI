import React from 'react';
import { Cpu, AlertCircle, Sparkles, Layers } from 'lucide-react';
import { UploadedFile, WasteClass } from '../../types';

interface PredictionCardProps {
  currentFile: UploadedFile | null;
}

const TRASHNET_CLASSES: { id: WasteClass; label: string; bin: string }[] = [
  { id: 'plastic', label: 'Plastic', bin: 'Recycling (Blue Bin)' },
  { id: 'paper', label: 'Paper', bin: 'Paper & Card (Blue Bin)' },
  { id: 'cardboard', label: 'Cardboard', bin: 'Recycling (Blue Bin)' },
  { id: 'glass', label: 'Glass', bin: 'Glass Recycling (Green Bin)' },
  { id: 'metal', label: 'Metal', bin: 'Metal Recycling (Yellow/Blue)' },
  { id: 'trash', label: 'Non-Recyclable Trash', bin: 'Landfill / General Waste (Black Bin)' },
];

export const PredictionCard: React.FC<PredictionCardProps> = ({ currentFile }) => {
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-2xs flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-sm font-semibold text-gray-900">AI Classification Result</h2>
            <p className="text-xs text-gray-500">Inference pipeline status and categorical confidence</p>
          </div>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
            Model Offline
          </span>
        </div>

        {/* Informative Alert - Strict Rule: Do not generate fake classifications */}
        <div className="bg-amber-50/70 border border-amber-200/80 rounded-xl p-4 mb-5">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
            <div>
              <h3 className="text-xs font-semibold text-amber-900">
                PyTorch Neural Network Not Connected (Phase 2)
              </h3>
              <p className="text-xs text-amber-700 mt-1 leading-relaxed">
                As per engineering standards, no simulated or mock predictions are shown.
                The classification head will be trained on the <strong>TrashNet</strong> dataset
                using transfer learning (MobileNetV2 / ResNet18) in Phase 2 before inference is enabled.
              </p>
            </div>
          </div>
        </div>

        {/* Prediction Target Classes Slots */}
        <div className="space-y-2.5">
          <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider flex items-center justify-between">
            <span>TrashNet Category Targets</span>
            <span>Softmax Output</span>
          </div>

          {TRASHNET_CLASSES.map((category) => (
            <div
              key={category.id}
              className="p-2.5 rounded-lg border border-gray-100 bg-gray-50/50 flex items-center justify-between text-xs"
            >
              <div className="flex items-center gap-2">
                <Layers className="w-3.5 h-3.5 text-gray-400" />
                <div>
                  <span className="font-medium text-gray-700 capitalize">{category.label}</span>
                  <span className="text-[10px] text-gray-400 block">{category.bin}</span>
                </div>
              </div>
              <span className="text-xs font-mono text-gray-400 bg-white px-2 py-0.5 rounded border border-gray-200">
                -- %
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Footer Info */}
      <div className="mt-5 pt-3 border-t border-gray-100 flex items-center justify-between text-xs text-gray-500">
        <span className="flex items-center gap-1.5">
          <Cpu className="w-3.5 h-3.5 text-gray-400" />
          {currentFile ? 'Image Loaded • Awaiting Model' : 'No Input Image'}
        </span>
        <span className="flex items-center gap-1 text-emerald-600 font-medium">
          <Sparkles className="w-3 h-3" /> Ready for weights
        </span>
      </div>
    </div>
  );
};
