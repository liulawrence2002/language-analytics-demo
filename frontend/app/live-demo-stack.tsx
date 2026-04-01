"use client";

import { startTransition, useEffect, useId, useRef, useState, type ChangeEvent } from "react";
import { MODEL_SPOTLIGHTS, type ModelSpotlight } from "./florence-content";
import type {
  AnalysisResponse,
  HealthPayload,
  ModelCatalogResponse,
  RuntimeModelSpec,
  TaskCatalogResponse,
} from "./demo-types";
import {
  Overlay,
  StatusChip,
  formatModelStateLabel,
  formatScore,
  joinUrl,
  trimTrailingSlash,
} from "./demo-ui";
import VisionConsole from "./vision-console";

interface LiveDemoStackProps {
  apiBaseUrl: string;
}

function toneForModelState(
  state: RuntimeModelSpec["state"] | undefined,
): "neutral" | "cyan" | "amber" | "green" | "red" {
  if (state === "ready") return "green";
  if (state === "loading" || state === "not_downloaded") return "amber";
  if (state === "error") return "red";
  if (state === "idle") return "cyan";
  return "neutral";
}

function SourceLinks({
  sourceHref,
  docsHref,
}: {
  sourceHref: string;
  docsHref?: string;
}) {
  return (
    <div className="demo-link-row">
      <a href={sourceHref} rel="noreferrer" target="_blank">
        Model card
      </a>
      {docsHref && (
        <a href={docsHref} rel="noreferrer" target="_blank">
          Docs
        </a>
      )}
    </div>
  );
}

function DemoHeader({
  spotlight,
  index,
  model,
  apiBaseUrl,
}: {
  spotlight: ModelSpotlight;
  index: number;
  model: RuntimeModelSpec | null;
  apiBaseUrl: string;
}) {
  return (
    <div className="demo-block-header">
      <div className="demo-lead-copy">
        <p className="section-kicker">Live Demo {String(index + 1).padStart(2, "0")}</p>
        <h3>{spotlight.title}</h3>
        <p>{spotlight.demoBlurb}</p>
      </div>

      <div className="demo-status-row">
        <StatusChip
          tone={toneForModelState(model?.state)}
          label={model ? formatModelStateLabel(model.state) : "Waiting for API"}
        />
        <StatusChip tone="cyan" label={apiBaseUrl} />
        <StatusChip
          tone={model?.cached ? "amber" : "neutral"}
          label={model?.cached ? "Local cache present" : "Download on first run"}
        />
      </div>
    </div>
  );
}

function RankedEntries({ result }: { result: AnalysisResponse | null }) {
  if (!result) {
    return (
      <div className="demo-empty-copy">
        Run the model to populate ranked predictions and the raw payload.
      </div>
    );
  }

  return (
    <div className="demo-summary-stack">
      {result.result.text && <p className="demo-narrative">{result.result.text}</p>}

      <div className="demo-result-list">
        {result.result.entries.map((entry, index) => (
          <div className="demo-result-row" key={`${entry.label ?? entry.sequence}-${index}`}>
            <span className="demo-result-index">
              {String(index + 1).padStart(2, "0")}
            </span>
            <span className="demo-result-copy">
              {entry.sequence ?? entry.label ?? "Prediction"}
            </span>
            <span className="demo-result-trailing">{formatScore(entry.score)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function QuickStats({
  model,
  spotlight,
  extras,
}: {
  model: RuntimeModelSpec | null;
  spotlight: ModelSpotlight;
  extras: Array<{ label: string; value: string }>;
}) {
  return (
    <div className="demo-telemetry-grid">
      <div className="demo-telemetry-card">
        <span>Model</span>
        <strong>{model?.repo_id ?? spotlight.title}</strong>
      </div>
      <div className="demo-telemetry-card">
        <span>Capability</span>
        <strong>{spotlight.capability}</strong>
      </div>
      <div className="demo-telemetry-card">
        <span>Runtime</span>
        <strong>
          {model?.device ?? "unknown"} / {model?.dtype ?? "unknown"}
        </strong>
      </div>
      <div className="demo-telemetry-card">
        <span>{extras[0]?.label ?? "State"}</span>
        <strong>{extras[0]?.value ?? "Waiting for input"}</strong>
      </div>
    </div>
  );
}

function DemoJumpNav() {
  return (
    <div className="demo-jump-row">
      {MODEL_SPOTLIGHTS.map((spotlight) => (
        <a className="demo-jump-link" href={spotlight.demoHref} key={spotlight.id}>
          {spotlight.title}
        </a>
      ))}
    </div>
  );
}

function GrammarDemo({
  apiBaseUrl,
  spotlight,
  model,
  index,
  onRuntimeRefresh,
}: {
  apiBaseUrl: string;
  spotlight: ModelSpotlight;
  model: RuntimeModelSpec | null;
  index: number;
  onRuntimeRefresh: () => Promise<void>;
}) {
  const inputId = useId();
  const [textInput, setTextInput] = useState(spotlight.seededInput ?? "");
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function runAnalysis() {
    if (!textInput.trim()) {
      setError("Enter a sentence before running the grammar classifier.");
      return;
    }

    const formData = new FormData();
    formData.append("model_id", spotlight.id);
    formData.append("text_input", textInput.trim());

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(joinUrl(apiBaseUrl, "/analyze"), {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(payload?.detail ?? `Analysis failed (${response.status})`);
      }

      const payload = (await response.json()) as AnalysisResponse;
      startTransition(() => setResult(payload));
      await onRuntimeRefresh();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Analysis failed unexpectedly.");
      await onRuntimeRefresh();
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="demo-surface demo-suite-section" id="demo-snowflake-arctic-xs-grammar-classifier">
      <DemoHeader apiBaseUrl={apiBaseUrl} index={index} model={model} spotlight={spotlight} />
      <QuickStats
        extras={[{ label: "Input mode", value: "Free-form English sentence" }]}
        model={model}
        spotlight={spotlight}
      />

      <div className="demo-layout demo-layout-text">
        <aside className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Prompt</p>
            <h4>Score grammar quality</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-selected-task">
              <span className="demo-meta-label">What this demo does</span>
              <strong>{spotlight.capability}</strong>
              <p>{spotlight.summary}</p>
            </div>

            <label className="demo-field" htmlFor={inputId}>
              <span className="demo-meta-label">Sentence</span>
              <textarea
                className="demo-field-input"
                id={inputId}
                onChange={(event) => setTextInput(event.target.value)}
                rows={6}
                value={textInput}
              />
            </label>

            <button
              className="demo-run-button"
              disabled={loading}
              onClick={() => {
                void runAnalysis();
              }}
              type="button"
            >
              {loading ? "Scoring..." : "Run grammar classifier"}
            </button>

            {error && (
              <div className="demo-error">
                <strong>Execution blocked</strong>
                <p>{error}</p>
              </div>
            )}

            {model?.error && (
              <div className="demo-error">
                <strong>Runtime</strong>
                <p>{model.error}</p>
              </div>
            )}

            <SourceLinks docsHref={spotlight.docsHref} sourceHref={spotlight.sourceHref} />
          </div>
        </aside>

        <section className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Result</p>
            <h4>Top label, confidence, and raw payload</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-summary-metrics">
              <div className="demo-mini-metric">
                <span>Top label</span>
                <strong>{result?.result.entries[0]?.label ?? "Waiting for run"}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Confidence</span>
                <strong>{formatScore(result?.result.entries[0]?.score)}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Predictions</span>
                <strong>{result?.result.entries.length ?? 0}</strong>
              </div>
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Ranked output</span>
              <RankedEntries result={result} />
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Raw payload</span>
              <pre className="demo-terminal">
                {JSON.stringify(result?.result.raw ?? null, null, 2)}
              </pre>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

function FillMaskDemo({
  apiBaseUrl,
  spotlight,
  model,
  index,
  onRuntimeRefresh,
}: {
  apiBaseUrl: string;
  spotlight: ModelSpotlight;
  model: RuntimeModelSpec | null;
  index: number;
  onRuntimeRefresh: () => Promise<void>;
}) {
  const inputId = useId();
  const [textInput, setTextInput] = useState(spotlight.seededInput ?? "");
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function runAnalysis() {
    if (!textInput.trim()) {
      setError("Enter a sentence containing one <mask> token.");
      return;
    }

    const formData = new FormData();
    formData.append("model_id", spotlight.id);
    formData.append("text_input", textInput.trim());

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(joinUrl(apiBaseUrl, "/analyze"), {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(payload?.detail ?? `Analysis failed (${response.status})`);
      }

      const payload = (await response.json()) as AnalysisResponse;
      startTransition(() => setResult(payload));
      await onRuntimeRefresh();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Analysis failed unexpectedly.");
      await onRuntimeRefresh();
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="demo-surface demo-suite-section" id="demo-xlm-roberta-large">
      <DemoHeader apiBaseUrl={apiBaseUrl} index={index} model={model} spotlight={spotlight} />
      <QuickStats
        extras={[{ label: "Input mode", value: "Sentence with one <mask>" }]}
        model={model}
        spotlight={spotlight}
      />

      <div className="demo-layout demo-layout-text">
        <aside className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Prompt</p>
            <h4>Fill one masked token</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-selected-task">
              <span className="demo-meta-label">What this demo does</span>
              <strong>{spotlight.capability}</strong>
              <p>{spotlight.summary}</p>
            </div>

            <div className="demo-inline-note">
              Use exactly one <code>&lt;mask&gt;</code> token in the sentence.
            </div>

            <label className="demo-field" htmlFor={inputId}>
              <span className="demo-meta-label">Masked sentence</span>
              <textarea
                className="demo-field-input"
                id={inputId}
                onChange={(event) => setTextInput(event.target.value)}
                rows={5}
                value={textInput}
              />
            </label>

            <button
              className="demo-run-button"
              disabled={loading}
              onClick={() => {
                void runAnalysis();
              }}
              type="button"
            >
              {loading ? "Ranking tokens..." : "Run XLM-R"}
            </button>

            {error && (
              <div className="demo-error">
                <strong>Execution blocked</strong>
                <p>{error}</p>
              </div>
            )}

            {model?.error && (
              <div className="demo-error">
                <strong>Runtime</strong>
                <p>{model.error}</p>
              </div>
            )}

            <SourceLinks docsHref={spotlight.docsHref} sourceHref={spotlight.sourceHref} />
          </div>
        </aside>

        <section className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Result</p>
            <h4>Top 5 completions and sequences</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-summary-metrics">
              <div className="demo-mini-metric">
                <span>Top token</span>
                <strong>{result?.result.entries[0]?.label ?? "Waiting for run"}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Confidence</span>
                <strong>{formatScore(result?.result.entries[0]?.score)}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Candidates</span>
                <strong>{result?.result.entries.length ?? 0}</strong>
              </div>
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Completions</span>
              <RankedEntries result={result} />
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Raw payload</span>
              <pre className="demo-terminal">
                {JSON.stringify(result?.result.raw ?? null, null, 2)}
              </pre>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

function ZeroShotDemo({
  apiBaseUrl,
  spotlight,
  model,
  index,
  onRuntimeRefresh,
}: {
  apiBaseUrl: string;
  spotlight: ModelSpotlight;
  model: RuntimeModelSpec | null;
  index: number;
  onRuntimeRefresh: () => Promise<void>;
}) {
  const sequenceId = useId();
  const labelsId = useId();
  const [textInput, setTextInput] = useState(spotlight.seededInput ?? "");
  const [candidateLabels, setCandidateLabels] = useState(spotlight.seededLabels ?? "");
  const [multiLabel, setMultiLabel] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function runAnalysis() {
    if (!textInput.trim()) {
      setError("Enter a sequence before running zero-shot classification.");
      return;
    }

    if (!candidateLabels.trim()) {
      setError("Enter at least one candidate label.");
      return;
    }

    const formData = new FormData();
    formData.append("model_id", spotlight.id);
    formData.append("text_input", textInput.trim());
    formData.append("candidate_labels", candidateLabels.trim());
    formData.append("multi_label", multiLabel ? "true" : "false");

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(joinUrl(apiBaseUrl, "/analyze"), {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(payload?.detail ?? `Analysis failed (${response.status})`);
      }

      const payload = (await response.json()) as AnalysisResponse;
      startTransition(() => setResult(payload));
      await onRuntimeRefresh();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Analysis failed unexpectedly.");
      await onRuntimeRefresh();
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="demo-surface demo-suite-section" id="demo-bart-large-mnli">
      <DemoHeader apiBaseUrl={apiBaseUrl} index={index} model={model} spotlight={spotlight} />
      <QuickStats
        extras={[{ label: "Input mode", value: multiLabel ? "Multi-label scoring" : "Single best label" }]}
        model={model}
        spotlight={spotlight}
      />

      <div className="demo-layout demo-layout-text">
        <aside className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Prompt</p>
            <h4>Rank candidate labels</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-selected-task">
              <span className="demo-meta-label">What this demo does</span>
              <strong>{spotlight.capability}</strong>
              <p>{spotlight.summary}</p>
            </div>

            <label className="demo-field" htmlFor={sequenceId}>
              <span className="demo-meta-label">Sequence</span>
              <textarea
                className="demo-field-input"
                id={sequenceId}
                onChange={(event) => setTextInput(event.target.value)}
                rows={5}
                value={textInput}
              />
            </label>

            <label className="demo-field" htmlFor={labelsId}>
              <span className="demo-meta-label">Candidate labels</span>
              <textarea
                className="demo-field-input"
                id={labelsId}
                onChange={(event) => setCandidateLabels(event.target.value)}
                rows={3}
                value={candidateLabels}
              />
            </label>

            <label className="demo-toggle-row">
              <input
                checked={multiLabel}
                onChange={(event) => setMultiLabel(event.target.checked)}
                type="checkbox"
              />
              <span>Enable multi-label scoring</span>
            </label>

            <button
              className="demo-run-button"
              disabled={loading}
              onClick={() => {
                void runAnalysis();
              }}
              type="button"
            >
              {loading ? "Ranking labels..." : "Run zero-shot classifier"}
            </button>

            {error && (
              <div className="demo-error">
                <strong>Execution blocked</strong>
                <p>{error}</p>
              </div>
            )}

            {model?.error && (
              <div className="demo-error">
                <strong>Runtime</strong>
                <p>{model.error}</p>
              </div>
            )}

            <SourceLinks docsHref={spotlight.docsHref} sourceHref={spotlight.sourceHref} />
          </div>
        </aside>

        <section className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Result</p>
            <h4>Ranked zero-shot label scores</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-summary-metrics">
              <div className="demo-mini-metric">
                <span>Top label</span>
                <strong>{result?.result.entries[0]?.label ?? "Waiting for run"}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Confidence</span>
                <strong>{formatScore(result?.result.entries[0]?.score)}</strong>
              </div>
              <div className="demo-mini-metric">
                <span>Mode</span>
                <strong>{multiLabel ? "Multi-label" : "Single-label"}</strong>
              </div>
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Ranked output</span>
              <RankedEntries result={result} />
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Raw payload</span>
              <pre className="demo-terminal">
                {JSON.stringify(result?.result.raw ?? null, null, 2)}
              </pre>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

function DetrDemo({
  apiBaseUrl,
  spotlight,
  model,
  index,
  onRuntimeRefresh,
}: {
  apiBaseUrl: string;
  spotlight: ModelSpotlight;
  model: RuntimeModelSpec | null;
  index: number;
  onRuntimeRefresh: () => Promise<void>;
}) {
  const thresholdId = useId();
  const imgRef = useRef<HTMLImageElement | null>(null);
  const uploadUrlRef = useRef<string | null>(null);
  const defaultImageCacheKeyRef = useRef(Date.now());
  const defaultImageUrl =
    `${joinUrl(apiBaseUrl, "/default-image")}?v=${defaultImageCacheKeyRef.current}`;

  const [threshold, setThreshold] = useState(spotlight.thresholdDefault ?? 0.9);
  const [useDefaultImage, setUseDefaultImage] = useState(true);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState(defaultImageUrl);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });
  const [renderedSize, setRenderedSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const imageNode = imgRef.current;
    if (!imageNode) {
      return;
    }

    const syncSize = () => {
      if (!imgRef.current) {
        return;
      }

      setRenderedSize({
        width: imgRef.current.clientWidth,
        height: imgRef.current.clientHeight,
      });
    };

    syncSize();

    const observer = new ResizeObserver(() => {
      syncSize();
    });

    observer.observe(imageNode);

    return () => {
      observer.disconnect();
    };
  }, [imageUrl]);

  useEffect(() => {
    return () => {
      if (uploadUrlRef.current) {
        URL.revokeObjectURL(uploadUrlRef.current);
      }
    };
  }, []);

  async function runAnalysis() {
    const formData = new FormData();
    formData.append("model_id", spotlight.id);
    formData.append("threshold", String(threshold));

    if (useDefaultImage) {
      formData.append("use_default", "true");
    } else if (imageFile) {
      formData.append("file", imageFile);
    } else {
      setError("Choose an image or switch back to the bundled sample.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(joinUrl(apiBaseUrl, "/analyze"), {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(payload?.detail ?? `Analysis failed (${response.status})`);
      }

      const payload = (await response.json()) as AnalysisResponse;
      startTransition(() => setResult(payload));
      await onRuntimeRefresh();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Analysis failed unexpectedly.");
      await onRuntimeRefresh();
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    if (uploadUrlRef.current) {
      URL.revokeObjectURL(uploadUrlRef.current);
    }

    const objectUrl = URL.createObjectURL(file);
    uploadUrlRef.current = objectUrl;

    startTransition(() => {
      setImageFile(file);
      setImageUrl(objectUrl);
      setUseDefaultImage(false);
      setResult(null);
      setError(null);
      setNaturalSize({ width: 0, height: 0 });
      setRenderedSize({ width: 0, height: 0 });
    });
  }

  function useBundledSample() {
    if (uploadUrlRef.current) {
      URL.revokeObjectURL(uploadUrlRef.current);
      uploadUrlRef.current = null;
    }

    startTransition(() => {
      setImageFile(null);
      setImageUrl(defaultImageUrl);
      setUseDefaultImage(true);
      setResult(null);
      setError(null);
      setNaturalSize({ width: 0, height: 0 });
      setRenderedSize({ width: 0, height: 0 });
    });
  }

  function onImageLoad() {
    if (!imgRef.current) {
      return;
    }

    setNaturalSize({
      width: imgRef.current.naturalWidth,
      height: imgRef.current.naturalHeight,
    });
    setRenderedSize({
      width: imgRef.current.clientWidth,
      height: imgRef.current.clientHeight,
    });
  }

  return (
    <div className="demo-surface demo-suite-section" id="demo-detr-resnet-50">
      <DemoHeader apiBaseUrl={apiBaseUrl} index={index} model={model} spotlight={spotlight} />
      <QuickStats
        extras={[{ label: "Threshold", value: threshold.toFixed(2) }]}
        model={model}
        spotlight={spotlight}
      />

      <div className="demo-layout demo-layout-detection">
        <aside className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Controls</p>
            <h4>Image and threshold</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-selected-task">
              <span className="demo-meta-label">What this demo does</span>
              <strong>{spotlight.capability}</strong>
              <p>{spotlight.summary}</p>
            </div>

            <label className="demo-upload-card">
              <input
                accept="image/*"
                className="sr-only"
                onChange={handleFileChange}
                type="file"
              />
              <span className="demo-upload-title">
                {imageFile ? imageFile.name : "Upload a target image"}
              </span>
              <span className="demo-upload-copy">
                Switch between your own image and the bundled sample.
              </span>
            </label>

            <button
              className={`demo-button ${useDefaultImage ? "demo-button-active" : ""}`}
              onClick={useBundledSample}
              type="button"
            >
              Use bundled sample
            </button>

            <label className="demo-field" htmlFor={thresholdId}>
              <span className="demo-meta-label">Confidence threshold</span>
              <input
                className="demo-field-input"
                id={thresholdId}
                max="1"
                min="0"
                onChange={(event) => setThreshold(Number(event.target.value))}
                step="0.05"
                type="number"
                value={threshold}
              />
            </label>

            <button
              className="demo-run-button"
              disabled={loading}
              onClick={() => {
                void runAnalysis();
              }}
              type="button"
            >
              {loading ? "Running DETR..." : "Run object detection"}
            </button>

            {error && (
              <div className="demo-error">
                <strong>Execution blocked</strong>
                <p>{error}</p>
              </div>
            )}

            {model?.error && (
              <div className="demo-error">
                <strong>Runtime</strong>
                <p>{model.error}</p>
              </div>
            )}

            <SourceLinks docsHref={spotlight.docsHref} sourceHref={spotlight.sourceHref} />
          </div>
        </aside>

        <section className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Canvas</p>
            <h4>Detections and box overlay</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-canvas-shell">
              <div className="demo-grid-backdrop" />
              <div className="demo-image-stage">
                <div className="demo-image-wrap">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    alt="DETR analysis target"
                    className="demo-image"
                    onLoad={onImageLoad}
                    ref={imgRef}
                    src={imageUrl}
                  />
                  <Overlay naturalSize={naturalSize} result={result} />
                </div>

                {loading && (
                  <div className="demo-loading-scrim">
                    <div className="demo-loading-stack">
                      <div className="demo-loader" />
                      <p>Running DETR on {model?.device ?? "runtime"}...</p>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="demo-summary-metrics">
              <div className="demo-mini-metric">
                <span>Natural</span>
                <strong>
                  {naturalSize.width > 0
                    ? `${naturalSize.width} x ${naturalSize.height}`
                    : "Waiting for image"}
                </strong>
              </div>
              <div className="demo-mini-metric">
                <span>Rendered</span>
                <strong>
                  {renderedSize.width > 0
                    ? `${renderedSize.width} x ${renderedSize.height}`
                    : "Waiting for stage"}
                </strong>
              </div>
              <div className="demo-mini-metric">
                <span>Detections</span>
                <strong>{result?.result.entries.length ?? 0}</strong>
              </div>
            </div>
          </div>
        </section>

        <aside className="demo-panel">
          <div className="demo-panel-header">
            <p className="section-kicker">Inspection</p>
            <h4>Ranked boxes and raw payload</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-nested-card">
              <span className="demo-meta-label">Detections</span>
              {result ? (
                <div className="demo-result-list">
                  {result.result.entries.map((entry, index) => (
                    <div className="demo-result-row" key={`${entry.label}-${index}`}>
                      <span className="demo-result-index">
                        {String(index + 1).padStart(2, "0")}
                      </span>
                      <span className="demo-result-copy">{entry.label ?? "Object"}</span>
                      <span className="demo-result-trailing">
                        {formatScore(entry.score)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="demo-empty-copy">
                  Run DETR to populate labeled detections and scores.
                </div>
              )}
            </div>

            <div className="demo-nested-card">
              <span className="demo-meta-label">Raw payload</span>
              <pre className="demo-terminal">
                {JSON.stringify(result?.result.raw ?? null, null, 2)}
              </pre>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

export default function LiveDemoStack({ apiBaseUrl }: LiveDemoStackProps) {
  const apiBase = trimTrailingSlash(apiBaseUrl);
  const [models, setModels] = useState<RuntimeModelSpec[]>([]);
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [tasks, setTasks] = useState<TaskCatalogResponse["tasks"]>([]);
  const [taskSources, setTaskSources] = useState<TaskCatalogResponse["sources"] | null>(null);
  const [booting, setBooting] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function bootstrap() {
      try {
        const [modelsResponse, tasksResponse, healthResponse] = await Promise.all([
          fetch(joinUrl(apiBase, "/models")),
          fetch(joinUrl(apiBase, "/tasks")),
          fetch(joinUrl(apiBase, "/health")),
        ]);

        if (!modelsResponse.ok || !tasksResponse.ok || !healthResponse.ok) {
          throw new Error("Unable to initialize the live demo stack.");
        }

        const modelsPayload = (await modelsResponse.json()) as ModelCatalogResponse;
        const tasksPayload = (await tasksResponse.json()) as TaskCatalogResponse;
        const healthPayload = (await healthResponse.json()) as HealthPayload;

        if (cancelled) {
          return;
        }

        startTransition(() => {
          setModels(modelsPayload.models);
          setTasks(tasksPayload.tasks);
          setTaskSources(tasksPayload.sources);
          setHealth(healthPayload);
        });
      } catch (caughtError) {
        if (!cancelled) {
          setBootError(
            caughtError instanceof Error
              ? caughtError.message
              : "Unable to initialize the live demo stack.",
          );
        }
      } finally {
        if (!cancelled) {
          setBooting(false);
        }
      }
    }

    void bootstrap();

    return () => {
      cancelled = true;
    };
  }, [apiBase]);

  async function refreshRuntime() {
    try {
      const [modelsResponse, healthResponse] = await Promise.all([
        fetch(joinUrl(apiBase, "/models")),
        fetch(joinUrl(apiBase, "/health")),
      ]);

      if (!modelsResponse.ok || !healthResponse.ok) {
        return;
      }

      const modelsPayload = (await modelsResponse.json()) as ModelCatalogResponse;
      const healthPayload = (await healthResponse.json()) as HealthPayload;

      startTransition(() => {
        setModels(modelsPayload.models);
        setHealth(healthPayload);
      });
    } catch {
      // Preserve the last known runtime snapshot when refresh fails.
    }
  }

  const runtimeFor = (id: ModelSpotlight["id"]) =>
    health?.models.find((model) => model.id === id) ??
    models.find((model) => model.id === id) ??
    null;

  return (
    <div className="demo-suite">
      <DemoJumpNav />

      {bootError && (
        <div className="demo-error">
          <strong>Demo bootstrap</strong>
          <p>{bootError}</p>
        </div>
      )}

      <VisionConsole
        apiBaseUrl={apiBase}
        booting={booting}
        catalogSources={taskSources}
        model={runtimeFor("florence-2-large")}
        onRuntimeRefresh={refreshRuntime}
        tasks={tasks}
      />
      <GrammarDemo
        apiBaseUrl={apiBase}
        index={1}
        model={runtimeFor("snowflake-arctic-xs-grammar-classifier")}
        onRuntimeRefresh={refreshRuntime}
        spotlight={MODEL_SPOTLIGHTS[1]!}
      />
      <FillMaskDemo
        apiBaseUrl={apiBase}
        index={2}
        model={runtimeFor("xlm-roberta-large")}
        onRuntimeRefresh={refreshRuntime}
        spotlight={MODEL_SPOTLIGHTS[2]!}
      />
      <DetrDemo
        apiBaseUrl={apiBase}
        index={3}
        model={runtimeFor("detr-resnet-50")}
        onRuntimeRefresh={refreshRuntime}
        spotlight={MODEL_SPOTLIGHTS[3]!}
      />
      <ZeroShotDemo
        apiBaseUrl={apiBase}
        index={4}
        model={runtimeFor("bart-large-mnli")}
        onRuntimeRefresh={refreshRuntime}
        spotlight={MODEL_SPOTLIGHTS[4]!}
      />
    </div>
  );
}
