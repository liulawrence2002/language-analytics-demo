"use client";

import { startTransition, useEffect, useId, useRef, useState, type ChangeEvent } from "react";
import type {
  AnalysisResponse,
  RuntimeModelSpec,
  TaskCatalogResponse,
  TaskGroup,
  TaskSpec,
} from "./demo-types";
import {
  Overlay,
  StatusChip,
  TaskGroupIcon,
  formatModelStateLabel,
  joinUrl,
  trimTrailingSlash,
} from "./demo-ui";

interface VisionConsoleProps {
  apiBaseUrl: string;
  model: RuntimeModelSpec | null;
  tasks: TaskSpec[];
  catalogSources: TaskCatalogResponse["sources"] | null;
  booting: boolean;
  onRuntimeRefresh: () => Promise<void>;
}

const DEFAULT_TASK = "<OD>";
const TASK_GROUP_ORDER: TaskGroup[] = ["Understanding", "Grounding", "Reading"];

function toneForModelState(
  state: RuntimeModelSpec["state"] | undefined,
): "neutral" | "cyan" | "amber" | "green" | "red" {
  if (state === "ready") return "green";
  if (state === "loading" || state === "not_downloaded") return "amber";
  if (state === "error") return "red";
  if (state === "idle") return "cyan";
  return "neutral";
}

function ResultSummary({
  selectedTask,
  result,
}: {
  selectedTask: TaskSpec | null;
  result: AnalysisResponse | null;
}) {
  if (!selectedTask) {
    return (
      <div className="demo-empty-copy">
        Task metadata will appear here once the Florence registry is available.
      </div>
    );
  }

  if (!result) {
    return (
      <div className="demo-empty-copy">
        Run a Florence task to populate normalized output, grouped detections,
        and the raw payload.
      </div>
    );
  }

  if (result.result.quad_boxes.length > 0) {
    return (
      <div className="demo-summary-stack">
        <div className="demo-summary-metrics">
          <div className="demo-mini-metric">
            <span>Text regions</span>
            <strong>{result.result.quad_boxes.length}</strong>
          </div>
          <div className="demo-mini-metric">
            <span>Image</span>
            <strong>
              {result.image?.width ?? 0} x {result.image?.height ?? 0}
            </strong>
          </div>
          <div className="demo-mini-metric">
            <span>Output</span>
            <strong>OCR regions</strong>
          </div>
        </div>

        <div className="demo-result-list">
          {result.result.labels.map((line, index) => (
            <div className="demo-result-row" key={`${line}-${index}`}>
              <span className="demo-result-index">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="demo-result-copy">{line}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (result.result.bboxes.length > 0) {
    return (
      <div className="demo-summary-stack">
        <div className="demo-summary-metrics">
          <div className="demo-mini-metric">
            <span>Regions</span>
            <strong>{result.result.bboxes.length}</strong>
          </div>
          <div className="demo-mini-metric">
            <span>Source</span>
            <strong>{result.image?.source ?? "n/a"}</strong>
          </div>
          <div className="demo-mini-metric">
            <span>Overlay</span>
            <strong>Bounding boxes</strong>
          </div>
        </div>

        <div className="demo-result-list">
          {result.result.groups.length > 0
            ? result.result.groups.map((group, index) => {
                const count = group.bboxes?.length ?? (group.bbox ? 1 : 0);

                return (
                  <div className="demo-result-row" key={`${group.label}-${index}`}>
                    <span className="demo-result-index">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="demo-result-copy">
                      {group.label || "Candidate region"}
                    </span>
                    <span className="demo-result-trailing">
                      {count} hit{count === 1 ? "" : "s"}
                    </span>
                  </div>
                );
              })
            : result.result.labels.map((label, index) => (
                <div className="demo-result-row" key={`${label}-${index}`}>
                  <span className="demo-result-index">
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  <span className="demo-result-copy">
                    {label || "Candidate region"}
                  </span>
                </div>
              ))}
        </div>
      </div>
    );
  }

  return (
    <div className="demo-summary-stack">
      <div className="demo-summary-metrics">
        <div className="demo-mini-metric">
          <span>Task</span>
          <strong>{result.task?.label ?? selectedTask.label}</strong>
        </div>
        <div className="demo-mini-metric">
          <span>Characters</span>
          <strong>{result.result.text?.length ?? 0}</strong>
        </div>
        <div className="demo-mini-metric">
          <span>Kind</span>
          <strong>{result.result.kind}</strong>
        </div>
      </div>

      {selectedTask.id === "<OCR>" ? (
        <pre className="demo-terminal">{result.result.text}</pre>
      ) : (
        <p className="demo-narrative">{result.result.text}</p>
      )}
    </div>
  );
}

export default function VisionConsole({
  apiBaseUrl,
  model,
  tasks,
  catalogSources,
  booting,
  onRuntimeRefresh,
}: VisionConsoleProps) {
  const apiBase = trimTrailingSlash(apiBaseUrl);
  const inputId = useId();
  const imgRef = useRef<HTMLImageElement | null>(null);
  const uploadUrlRef = useRef<string | null>(null);
  const defaultImageUrl = joinUrl(apiBase, "/default-image");

  const [selectedTaskId, setSelectedTaskId] = useState<string>(DEFAULT_TASK);
  const [phraseInput, setPhraseInput] = useState("");
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [useDefaultImage, setUseDefaultImage] = useState(true);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState(defaultImageUrl);
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });
  const [renderedSize, setRenderedSize] = useState({ width: 0, height: 0 });

  const selectedTask =
    tasks.find((task) => task.id === selectedTaskId) ??
    tasks.find((task) => task.id === DEFAULT_TASK) ??
    tasks[0] ??
    null;

  useEffect(() => {
    setSelectedTaskId((current) => {
      if (tasks.some((task) => task.id === current)) {
        return current;
      }

      return (
        tasks.find((task) => task.id === DEFAULT_TASK)?.id ??
        tasks[0]?.id ??
        DEFAULT_TASK
      );
    });
  }, [tasks]);

  useEffect(() => {
    if (!selectedTask?.requires_text_input) {
      return;
    }

    setPhraseInput((current) => {
      if (current.trim().length > 0) {
        return current;
      }

      return selectedTask.sample_input ?? "";
    });
  }, [selectedTask]);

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
    if (!selectedTask) {
      return;
    }

    if (selectedTask.requires_text_input && phraseInput.trim().length === 0) {
      setError("This Florence-2 task requires a caption before it can run.");
      return;
    }

    const formData = new FormData();
    formData.append("model_id", model?.id ?? "florence-2-large");
    formData.append("task", selectedTask.id);

    if (useDefaultImage) {
      formData.append("use_default", "true");
    } else if (imageFile) {
      formData.append("file", imageFile);
    } else {
      setError("Choose an image or switch back to the bundled sample.");
      return;
    }

    if (selectedTask.requires_text_input) {
      formData.append("text_input", phraseInput.trim());
    }

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(joinUrl(apiBase, "/analyze"), {
        body: formData,
        method: "POST",
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as {
          detail?: string;
        } | null;

        throw new Error(payload?.detail ?? `Analysis failed (${response.status})`);
      }

      const payload = (await response.json()) as AnalysisResponse;
      startTransition(() => {
        setResult(payload);
      });
      await onRuntimeRefresh();
    } catch (caughtError) {
      setError(
        caughtError instanceof Error ? caughtError.message : "Analysis failed unexpectedly.",
      );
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

  const tasksByGroup = TASK_GROUP_ORDER.map((group) => ({
    group,
    items: tasks.filter((task) => task.group === group),
  })).filter((entry) => entry.items.length > 0);

  return (
    <div className="demo-surface demo-suite-section" id="demo-florence-2-large">
      <div className="demo-block-header">
        <div className="demo-lead-copy">
          <p className="section-kicker">Live Demo 01</p>
          <h3>Florence-2 Large</h3>
          <p>
            Work directly against the Florence prompt surface used throughout
            the repo context above. This is still the richest image workbench
            on the page.
          </p>
        </div>

        <div className="demo-status-row">
          <StatusChip
            tone={toneForModelState(model?.state)}
            label={model ? formatModelStateLabel(model.state) : "Waiting for API"}
          />
          <StatusChip tone="cyan" label={apiBase} />
          <StatusChip
            tone={model?.cached ? "amber" : "neutral"}
            label={model?.cached ? "Local cache present" : "Download on first run"}
          />
        </div>
      </div>

      <div className="demo-telemetry-grid">
        <div className="demo-telemetry-card">
          <span>Model</span>
          <strong>{model?.repo_id ?? "Loading runtime metadata"}</strong>
        </div>
        <div className="demo-telemetry-card">
          <span>Runtime</span>
          <strong>
            {model?.device ?? "unknown"} / {model?.dtype ?? "unknown"}
          </strong>
        </div>
        <div className="demo-telemetry-card">
          <span>Image source</span>
          <strong>
            {useDefaultImage ? "Bundled sample" : imageFile?.name ?? "Upload pending"}
          </strong>
        </div>
        <div className="demo-telemetry-card">
          <span>Task</span>
          <strong>{selectedTask?.label ?? "Loading task registry"}</strong>
        </div>
      </div>

      <div className="demo-layout demo-layout-florence">
        <aside className="demo-panel demo-panel-rail">
          <div className="demo-panel-header">
            <p className="section-kicker">Controls</p>
            <h4>Image, task, and prompt rail</h4>
          </div>

          <div className="demo-panel-body demo-stack">
            <div className="demo-stack">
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
                  Use your own asset or stay with the bundled Florence sample.
                </span>
              </label>

              <button
                className={`demo-button ${useDefaultImage ? "demo-button-active" : ""}`}
                onClick={useBundledSample}
                type="button"
              >
                Use bundled sample
              </button>
            </div>

            <div className="demo-selected-task">
              <span className="demo-meta-label">Current task</span>
              <strong>{selectedTask?.label ?? "Loading..."}</strong>
              <p>{selectedTask?.description ?? "Waiting for task metadata."}</p>
            </div>

            <div className="demo-stack">
              <span className="demo-meta-label">Task registry</span>

              <div className="demo-panel-scroll demo-stack">
                {booting ? (
                  <div className="demo-empty-copy">Loading Florence-2 task registry...</div>
                ) : (
                  tasksByGroup.map((group) => (
                    <div className="demo-task-group" key={group.group}>
                      <div className="demo-task-group-header">
                        <TaskGroupIcon group={group.group} />
                        <span>{group.group}</span>
                      </div>

                      <div className="demo-task-list">
                        {group.items.map((task) => (
                          <button
                            className="demo-task-button"
                            data-active={task.id === selectedTask?.id}
                            key={task.id}
                            onClick={() => {
                              setSelectedTaskId(task.id);
                              setResult(null);
                              setError(null);
                            }}
                            type="button"
                          >
                            <strong>{task.label}</strong>
                            <span>{task.description}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>

            {selectedTask?.requires_text_input && (
              <label className="demo-field" htmlFor={inputId}>
                <span className="demo-meta-label">
                  {selectedTask.input_label ?? "Additional input"}
                </span>
                <textarea
                  className="demo-field-input"
                  id={inputId}
                  onChange={(event) => setPhraseInput(event.target.value)}
                  placeholder={selectedTask.input_placeholder ?? ""}
                  rows={4}
                  value={phraseInput}
                />
              </label>
            )}

            <button
              className="demo-run-button"
              disabled={loading || booting}
              onClick={() => {
                void runAnalysis();
              }}
              type="button"
            >
              {loading ? "Running Florence-2..." : "Run Florence task"}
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
          </div>
        </aside>

        <div className="demo-stage-stack">
          <section className="demo-panel">
            <div className="demo-panel-header">
              <p className="section-kicker">Canvas</p>
              <h4>Preview, overlays, and output geometry</h4>
            </div>

            <div className="demo-panel-body demo-stack">
              <div className="demo-prompt-brief">
                <div>
                  <span className="demo-meta-label">Prompt contract</span>
                  <p>{selectedTask?.prompt_preview ?? "Select a Florence-2 task."}</p>
                </div>
                <div>
                  <span className="demo-meta-label">Output shape</span>
                  <p>{selectedTask?.result_shape ?? "Task metadata pending"}</p>
                </div>
              </div>

              <div className="demo-canvas-shell">
                <div className="demo-grid-backdrop" />

                <div className="demo-image-stage">
                  <div className="demo-image-wrap">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      alt="Florence-2 analysis target"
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
                        <p>
                          Running the selected Florence-2 task on{" "}
                          {model?.device ?? "runtime"}...
                        </p>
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
                  <span>Overlay mode</span>
                  <strong>
                    {result?.result.quad_boxes.length
                      ? "Quadrilateral OCR"
                      : result?.result.bboxes.length
                        ? "Bounding boxes"
                        : "Text only"}
                  </strong>
                </div>
              </div>
            </div>
          </section>

          <div className="demo-detail-grid">
            <aside className="demo-panel">
              <div className="demo-panel-header">
                <p className="section-kicker">Inspection</p>
                <h4>Normalized summary</h4>
              </div>

              <div className="demo-panel-body demo-stack">
                <div className="demo-nested-card">
                  <span className="demo-meta-label">Result summary</span>
                  <ResultSummary result={result} selectedTask={selectedTask} />
                </div>
              </div>
            </aside>

            <aside className="demo-panel">
              <div className="demo-panel-header">
                <p className="section-kicker">Reference</p>
                <h4>Task brief and raw payload</h4>
              </div>

              <div className="demo-panel-body demo-stack">
                <div className="demo-nested-card">
                  <span className="demo-meta-label">Task brief</span>
                  <div className="demo-brief-grid">
                    <span>Token</span>
                    <code>{selectedTask?.id ?? "Loading"}</code>
                    <span>Prompt</span>
                    <code>{selectedTask?.prompt_preview ?? "Waiting for task metadata"}</code>
                    <span>Output</span>
                    <span>{selectedTask?.result_shape ?? "Unknown"}</span>
                  </div>

                  <div className="demo-link-row">
                    <a
                      href={catalogSources?.transformers_docs ?? selectedTask?.docs_url ?? "#"}
                      rel="noreferrer"
                      target="_blank"
                    >
                      Transformers docs
                    </a>
                    <a
                      href={catalogSources?.model_card ?? selectedTask?.model_card_url ?? "#"}
                      rel="noreferrer"
                      target="_blank"
                    >
                      Model card
                    </a>
                  </div>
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
      </div>
    </div>
  );
}
