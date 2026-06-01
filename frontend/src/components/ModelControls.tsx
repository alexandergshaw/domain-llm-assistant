"use client";

import { ModelParams } from "@/lib/types";

interface ModelControlsProps {
  params: ModelParams;
  onChange: (params: ModelParams) => void;
  useRetrieval: boolean;
  onToggleRetrieval: (value: boolean) => void;
}

interface SliderProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}

function Slider({ id, label, value, min, max, step, onChange }: SliderProps) {
  return (
    <div>
      <label htmlFor={id} className="flex justify-between text-xs font-medium text-gray-600 mb-1">
        <span>{label}</span>
        <span className="text-gray-800 tabular-nums">{value}</span>
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-blue-600"
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
      />
    </div>
  );
}

export default function ModelControls({
  params,
  onChange,
  useRetrieval,
  onToggleRetrieval,
}: ModelControlsProps) {
  return (
    <section
      className="rounded-xl border border-gray-200 bg-gray-50 p-4 space-y-4"
      aria-label="Model controls"
    >
      <h2 className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
        Settings
      </h2>

      {/* Retrieval toggle */}
      <div className="flex items-center justify-between">
        <label htmlFor="retrieval-toggle" className="text-xs font-medium text-gray-600">
          Use retrieval
        </label>
        <button
          id="retrieval-toggle"
          role="switch"
          aria-checked={useRetrieval}
          onClick={() => onToggleRetrieval(!useRetrieval)}
          className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500 ${
            useRetrieval ? "bg-blue-600" : "bg-gray-300"
          }`}
          aria-label="Toggle document retrieval"
        >
          <span
            className={`inline-block h-4 w-4 rounded-full bg-white shadow transition-transform ${
              useRetrieval ? "translate-x-4" : "translate-x-0.5"
            }`}
          />
        </button>
      </div>

      {/* Sliders */}
      <Slider
        id="temperature"
        label="Temperature"
        value={params.temperature}
        min={0.0}
        max={2.0}
        step={0.05}
        onChange={(v) => onChange({ ...params, temperature: v })}
      />
      <Slider
        id="top-k"
        label="Top-K"
        value={params.top_k}
        min={1}
        max={200}
        step={1}
        onChange={(v) => onChange({ ...params, top_k: v })}
      />
      <Slider
        id="max-new-tokens"
        label="Max new tokens"
        value={params.max_new_tokens}
        min={32}
        max={2048}
        step={32}
        onChange={(v) => onChange({ ...params, max_new_tokens: v })}
      />
    </section>
  );
}
