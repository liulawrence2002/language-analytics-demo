"use client";

import type { AnalysisResponse, ModelState, TaskGroup } from "./demo-types";

const OVERLAY_COLORS = [
  "#84d8ff",
  "#ffb768",
  "#85e7cc",
  "#aab8ff",
  "#ffd166",
  "#c7f0ff",
  "#95e9a7",
  "#f6c3ff",
];

export function trimTrailingSlash(value: string) {
  return value.replace(/\/+$/, "");
}

export function joinUrl(base: string, path: string) {
  const normalizedBase = trimTrailingSlash(base);
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${normalizedBase}${normalizedPath}`;
}

export function formatModelStateLabel(state: ModelState) {
  if (state === "ready") return "Model ready";
  if (state === "loading") return "Loading weights";
  if (state === "error") return "Runtime error";
  if (state === "not_downloaded") return "Not downloaded";
  return "Cache available";
}

export function formatScore(score: number | undefined) {
  if (typeof score !== "number" || Number.isNaN(score)) {
    return "n/a";
  }

  return `${(score * 100).toFixed(score >= 0.1 ? 1 : 2)}%`;
}

export function TaskGroupIcon({ group }: { group: TaskGroup }) {
  if (group === "Understanding") {
    return (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="demo-icon">
        <path
          d="M12 6v6l4 2"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth="1.6"
        />
        <circle cx="12" cy="12" r="8" strokeWidth="1.6" />
      </svg>
    );
  }

  if (group === "Reading") {
    return (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="demo-icon">
        <path
          d="M6 6h12M6 10h9M6 14h12M6 18h7"
          strokeLinecap="round"
          strokeWidth="1.6"
        />
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" className="demo-icon">
      <path
        d="M4 8h16M4 16h16M8 4v16M16 4v16"
        strokeLinecap="round"
        strokeWidth="1.6"
      />
    </svg>
  );
}

export function StatusChip({
  tone,
  label,
}: {
  tone: "neutral" | "cyan" | "amber" | "green" | "red";
  label: string;
}) {
  return (
    <span className={`demo-chip demo-chip-${tone}`}>
      <span className="demo-chip-dot" />
      {label}
    </span>
  );
}

export function Overlay({
  result,
  naturalSize,
}: {
  result: AnalysisResponse | null;
  naturalSize: { width: number; height: number };
}) {
  if (!result || naturalSize.width === 0 || naturalSize.height === 0) {
    return null;
  }

  if (result.result.bboxes.length === 0 && result.result.quad_boxes.length === 0) {
    return null;
  }

  return (
    <svg
      aria-hidden="true"
      className="demo-overlay"
      preserveAspectRatio="none"
      viewBox={`0 0 ${naturalSize.width} ${naturalSize.height}`}
    >
      {result.result.bboxes.map((bbox, index) => {
        const [x1, y1, x2, y2] = bbox;
        const color = OVERLAY_COLORS[index % OVERLAY_COLORS.length];
        const label = result.result.labels[index] || `Region ${index + 1}`;

        return (
          <g key={`bbox-${index}`}>
            <rect
              fill="none"
              height={Math.max(y2 - y1, 1)}
              stroke={color}
              strokeWidth={2}
              width={Math.max(x2 - x1, 1)}
              x={x1}
              y={y1}
            />
            <text
              fill={color}
              fontSize="14"
              fontWeight="600"
              x={x1 + 6}
              y={Math.max(y1 - 8, 12)}
            >
              {label}
            </text>
          </g>
        );
      })}

      {result.result.quad_boxes.map((quad, index) => {
        const color = OVERLAY_COLORS[index % OVERLAY_COLORS.length];
        const label = result.result.labels[index] || `Text ${index + 1}`;
        const points = `${quad[0]},${quad[1]} ${quad[2]},${quad[3]} ${quad[4]},${quad[5]} ${quad[6]},${quad[7]}`;

        return (
          <g key={`quad-${index}`}>
            <polygon
              fill="rgba(132, 216, 255, 0.08)"
              points={points}
              stroke={color}
              strokeWidth={2}
            />
            <text
              fill={color}
              fontSize="14"
              fontWeight="600"
              x={quad[0] + 6}
              y={Math.max(quad[1] - 8, 12)}
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
