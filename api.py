from __future__ import annotations

import gc
import io
import mimetypes
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from transformers import (
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForObjectDetection,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    pipeline,
)

app = FastAPI(title="Vision Model Demo API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "default-image.jpg"
LOCAL_FILES_ONLY = os.getenv("DEMO_LOCAL_FILES_ONLY", "0").lower() in {"1", "true", "yes"}
DOWNLOAD_ON_DEMAND = not LOCAL_FILES_ONLY

FLORENCE_REPO_ID = os.getenv("FLORENCE_MODEL_ID", "microsoft/Florence-2-large")
FLORENCE_MODEL_KEY = "florence-2-large"
GRAMMAR_MODEL_KEY = "snowflake-arctic-xs-grammar-classifier"
XLMR_MODEL_KEY = "xlm-roberta-large"
DETR_MODEL_KEY = "detr-resnet-50"
BART_MODEL_KEY = "bart-large-mnli"

FLORENCE_DOCS_URL = "https://huggingface.co/docs/transformers/main/en/model_doc/florence2"
DETR_DOCS_URL = "https://huggingface.co/docs/transformers/main/en/model_doc/detr"
BART_DOCS_URL = "https://huggingface.co/docs/transformers/main/en/model_doc/bart"

device = "cuda:0" if torch.cuda.is_available() else "cpu"
pipeline_device = 0 if torch.cuda.is_available() else -1
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32


@dataclass(frozen=True)
class TaskSpec:
    id: str
    label: str
    description: str
    group: str
    result_kind: str
    prompt_preview: str
    result_shape: str
    requires_text_input: bool = False
    input_label: str | None = None
    input_placeholder: str | None = None
    sample_input: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    repo_id: str
    label: str
    provider: str
    summary: str
    capability_label: str
    demo_kind: str
    modality: str
    source_url: str
    docs_url: str | None = None
    supports_default_image: bool = False
    supports_file_upload: bool = False
    requires_task_catalog: bool = False
    requires_text_input: bool = False
    requires_candidate_labels: bool = False
    requires_mask_token: bool = False
    default_threshold: float | None = None


PHRASE_GROUNDING_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"
DEFAULT_FLORENCE_TASK = "<OD>"

TASKS = [
    TaskSpec(
        id="<OD>",
        label="Object Detection",
        description="Locate objects and return labeled bounding boxes.",
        group="Grounding",
        result_kind="bboxes",
        prompt_preview="Locate the objects with category name in the image.",
        result_shape="labels + bboxes",
    ),
    TaskSpec(
        id="<CAPTION>",
        label="Caption",
        description="Generate a concise single-sentence summary of the image.",
        group="Understanding",
        result_kind="text",
        prompt_preview="What does the image describe?",
        result_shape="text",
    ),
    TaskSpec(
        id="<DETAILED_CAPTION>",
        label="Detailed Caption",
        description="Describe the scene in richer detail than the base caption task.",
        group="Understanding",
        result_kind="text",
        prompt_preview="Describe in detail what is shown in the image.",
        result_shape="text",
    ),
    TaskSpec(
        id="<MORE_DETAILED_CAPTION>",
        label="More Detailed Caption",
        description="Generate a paragraph-style explanation of the full scene.",
        group="Understanding",
        result_kind="text",
        prompt_preview="Describe with a paragraph what is shown in the image.",
        result_shape="text",
    ),
    TaskSpec(
        id="<OCR>",
        label="OCR",
        description="Extract plain text from the image.",
        group="Reading",
        result_kind="text",
        prompt_preview="What is the text in the image?",
        result_shape="text",
    ),
    TaskSpec(
        id="<OCR_WITH_REGION>",
        label="OCR With Region",
        description="Extract text and return quadrilateral regions for each text span.",
        group="Reading",
        result_kind="quad_boxes",
        prompt_preview="What is the text in the image, with regions?",
        result_shape="labels + quad_boxes",
    ),
    TaskSpec(
        id="<DENSE_REGION_CAPTION>",
        label="Dense Region Caption",
        description="Caption many regions across the image with localized boxes.",
        group="Grounding",
        result_kind="bboxes",
        prompt_preview="Locate the objects in the image, with their descriptions.",
        result_shape="labels + bboxes",
    ),
    TaskSpec(
        id="<REGION_PROPOSAL>",
        label="Region Proposal",
        description="Return candidate proposal boxes without requiring labels.",
        group="Grounding",
        result_kind="bboxes",
        prompt_preview="Locate the region proposals in the image.",
        result_shape="bboxes",
    ),
    TaskSpec(
        id=PHRASE_GROUNDING_TASK,
        label="Caption To Phrase Grounding",
        description="Locate phrases from a user-provided caption within the image.",
        group="Grounding",
        result_kind="bboxes",
        prompt_preview="Locate the phrases in the caption: {input}",
        result_shape="labels + bboxes",
        requires_text_input=True,
        input_label="Caption to ground",
        input_placeholder="A green car parked in front of a yellow building.",
        sample_input="A green car parked in front of a yellow building.",
    ),
]
TASKS_BY_ID = {task.id: task for task in TASKS}

MODEL_SPECS = [
    ModelSpec(
        id=FLORENCE_MODEL_KEY,
        repo_id=FLORENCE_REPO_ID,
        label="Florence-2 Large",
        provider="Microsoft",
        summary="Unified prompt-based vision-language model for captioning, OCR, and grounding.",
        capability_label="Prompt-driven vision",
        demo_kind="florence",
        modality="image",
        source_url="https://huggingface.co/microsoft/Florence-2-large",
        docs_url=FLORENCE_DOCS_URL,
        supports_default_image=True,
        supports_file_upload=True,
        requires_task_catalog=True,
    ),
    ModelSpec(
        id=GRAMMAR_MODEL_KEY,
        repo_id="agentlans/snowflake-arctic-xs-grammar-classifier",
        label="Snowflake Arctic XS Grammar Classifier",
        provider="agentlans",
        summary="Compact English grammar classifier suited to writing-assistance checks.",
        capability_label="Grammar classification",
        demo_kind="grammar",
        modality="text",
        source_url="https://huggingface.co/agentlans/snowflake-arctic-xs-grammar-classifier",
        requires_text_input=True,
    ),
    ModelSpec(
        id=XLMR_MODEL_KEY,
        repo_id="FacebookAI/xlm-roberta-large",
        label="XLM-RoBERTa Large",
        provider="Facebook AI",
        summary="Large multilingual masked-language model spanning 100 languages.",
        capability_label="Multilingual fill-mask",
        demo_kind="fill_mask",
        modality="text",
        source_url="https://huggingface.co/FacebookAI/xlm-roberta-large",
        requires_text_input=True,
        requires_mask_token=True,
    ),
    ModelSpec(
        id=DETR_MODEL_KEY,
        repo_id="facebook/detr-resnet-50",
        label="DETR ResNet-50",
        provider="Facebook AI",
        summary="End-to-end object detector trained on COCO with transformer-based set prediction.",
        capability_label="Object detection",
        demo_kind="detr",
        modality="image",
        source_url="https://huggingface.co/facebook/detr-resnet-50",
        docs_url=DETR_DOCS_URL,
        supports_default_image=True,
        supports_file_upload=True,
        default_threshold=0.9,
    ),
    ModelSpec(
        id=BART_MODEL_KEY,
        repo_id="facebook/bart-large-mnli",
        label="BART Large MNLI",
        provider="Facebook AI",
        summary="Natural-language-inference checkpoint widely used for zero-shot text classification.",
        capability_label="Zero-shot classification",
        demo_kind="zero_shot",
        modality="text",
        source_url="https://huggingface.co/facebook/bart-large-mnli",
        docs_url=BART_DOCS_URL,
        requires_text_input=True,
        requires_candidate_labels=True,
    ),
]
MODEL_SPECS_BY_ID = {model.id: model for model in MODEL_SPECS}
MODEL_ERRORS: dict[str, str | None] = {model.id: None for model in MODEL_SPECS}

_active_model_id: str | None = None
_active_resources: Any = None
_loading_model_id: str | None = None
_runtime_lock = threading.Lock()


def _is_model_cached(repo_id: str) -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    direct_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
    if direct_cache.exists():
        return True

    snapshots = list(cache_root.glob(f"models--{repo_id.replace('/', '--')}/snapshots/*"))
    return len(snapshots) > 0


def _clear_runtime_resources() -> None:
    global _active_model_id, _active_resources

    _active_model_id = None
    _active_resources = None
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_runtime_resources(spec: ModelSpec) -> Any:
    # Only force offline loading when explicitly requested. Transformers already
    # uses the local cache by default, and setting local_files_only=True just
    # because a snapshot directory exists can prevent missing weights from being
    # repaired from the Hub when a cache is partial or stale.
    local_files_only = LOCAL_FILES_ONLY

    if spec.id == FLORENCE_MODEL_KEY:
        model = AutoModelForCausalLM.from_pretrained(
            spec.repo_id,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            local_files_only=local_files_only,
        ).to(device)
        processor = AutoProcessor.from_pretrained(
            spec.repo_id,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        return {"model": model, "processor": processor}

    if spec.id == DETR_MODEL_KEY:
        processor = AutoImageProcessor.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        model = AutoModelForObjectDetection.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
            use_pretrained_backbone=False,
        ).to(device)
        return {"model": model, "processor": processor}

    if spec.id == GRAMMAR_MODEL_KEY:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        return pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=pipeline_device,
        )

    if spec.id == XLMR_MODEL_KEY:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        model = AutoModelForMaskedLM.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        return pipeline(
            "fill-mask",
            model=model,
            tokenizer=tokenizer,
            device=pipeline_device,
        )

    if spec.id == BART_MODEL_KEY:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.repo_id,
            local_files_only=local_files_only,
        )
        return pipeline(
            "zero-shot-classification",
            model=model,
            tokenizer=tokenizer,
            device=pipeline_device,
        )

    raise HTTPException(status_code=400, detail=f"Unsupported model: {spec.id}")


def _with_model_resources(spec: ModelSpec, callback: Callable[[Any], Any]) -> Any:
    global _active_model_id, _active_resources, _loading_model_id

    with _runtime_lock:
        if spec.id != _active_model_id or _active_resources is None:
            _loading_model_id = spec.id
            MODEL_ERRORS[spec.id] = None
            _clear_runtime_resources()

            try:
                _active_resources = _load_runtime_resources(spec)
                _active_model_id = spec.id
            except Exception as exc:  # pragma: no cover - exercised through mocks
                _loading_model_id = None
                MODEL_ERRORS[spec.id] = str(exc)
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"{spec.label} could not be loaded. "
                        "The first run may need to download weights from Hugging Face."
                        if DOWNLOAD_ON_DEMAND
                        else f"{spec.label} could not be loaded from the local Hugging Face cache."
                    ),
                ) from exc

            _loading_model_id = None

        MODEL_ERRORS[spec.id] = None

        try:
            result = callback(_active_resources)
        except HTTPException as exc:
            MODEL_ERRORS[spec.id] = str(exc.detail)
            raise
        except Exception as exc:
            MODEL_ERRORS[spec.id] = str(exc)
            raise HTTPException(
                status_code=500,
                detail=f"{spec.label} execution failed: {exc}",
            ) from exc

        MODEL_ERRORS[spec.id] = None
        return result


def _get_model_runtime_state(spec: ModelSpec) -> dict[str, Any]:
    cached = _is_model_cached(spec.repo_id)
    error = MODEL_ERRORS.get(spec.id)

    if spec.id == _loading_model_id:
        state = "loading"
    elif error:
        state = "error"
    elif spec.id == _active_model_id and _active_resources is not None:
        state = "ready"
    elif cached:
        state = "idle"
    else:
        state = "not_downloaded"

    return {
        "state": state,
        "error": error,
        "cached": cached,
        "current": spec.id == _active_model_id and _active_resources is not None,
    }


def serialize_task(task: TaskSpec) -> dict[str, Any]:
    payload = asdict(task)
    payload["docs_url"] = FLORENCE_DOCS_URL
    payload["model_card_url"] = MODEL_SPECS_BY_ID[FLORENCE_MODEL_KEY].source_url
    payload["model_id"] = FLORENCE_MODEL_KEY
    return payload


def serialize_model(spec: ModelSpec) -> dict[str, Any]:
    payload = asdict(spec)
    payload.update(_get_model_runtime_state(spec))
    payload["device"] = device
    payload["dtype"] = str(torch_dtype).replace("torch.", "")
    payload["download_on_demand"] = DOWNLOAD_ON_DEMAND
    return payload


def _open_uploaded_image(contents: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


def _open_default_image() -> Image.Image:
    if not DEFAULT_IMAGE.exists():
        raise HTTPException(status_code=404, detail=f"Default image not found at {DEFAULT_IMAGE}")

    try:
        return Image.open(DEFAULT_IMAGE).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=500, detail="Default image could not be opened.") from exc


def _compose_florence_prompt(task_id: str, text_input: str | None) -> str:
    if task_id == PHRASE_GROUNDING_TASK:
        if not text_input or not text_input.strip():
            raise HTTPException(
                status_code=400,
                detail="text_input is required for <CAPTION_TO_PHRASE_GROUNDING>.",
            )
        return f"{task_id}{text_input.strip()}"

    return task_id


def _normalize_instances(items: list[Any]) -> dict[str, Any]:
    labels: list[str] = []
    scores: list[float] = []
    bboxes: list[list[float]] = []
    quad_boxes: list[list[float]] = []
    groups: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            continue

        if "quad_box" in item:
            quad = [float(value) for value in item["quad_box"]]
            label = str(item.get("text", ""))
            quad_boxes.append(quad)
            labels.append(label)
            entries.append({"label": label, "quad_box": quad})
            groups.append({"label": label, "quad_box": quad})
            continue

        label = str(item.get("cat_name", "")).strip()
        score = item.get("score")
        bbox_value = item.get("bbox")

        if score is not None:
            scores.append(float(score))

        if isinstance(bbox_value, list) and bbox_value and isinstance(bbox_value[0], list):
            group_boxes = []
            for bbox in bbox_value:
                normalized_box = [float(value) for value in bbox]
                bboxes.append(normalized_box)
                labels.append(label)
                group_boxes.append(normalized_box)
                entries.append({"label": label, "bbox": normalized_box})
            groups.append({"label": label, "bboxes": group_boxes})
            continue

        if isinstance(bbox_value, list):
            normalized_box = [float(value) for value in bbox_value]
            bboxes.append(normalized_box)
            labels.append(label)
            entries.append({"label": label, "bbox": normalized_box})
            groups.append({"label": label, "bbox": normalized_box})

    kind = "quad_boxes" if quad_boxes else "bboxes" if bboxes else "text"
    return {
        "kind": kind,
        "text": "\n".join(label for label in labels if label).strip() or None,
        "labels": labels,
        "scores": scores,
        "bboxes": bboxes,
        "quad_boxes": quad_boxes,
        "groups": groups,
        "entries": entries,
        "raw": items,
    }


def normalize_inference_output(task_id: str, raw_output: dict[str, Any]) -> dict[str, Any]:
    task_payload = raw_output.get(task_id, raw_output)

    if isinstance(task_payload, str):
        return {
            "kind": "text",
            "text": task_payload,
            "labels": [],
            "scores": [],
            "bboxes": [],
            "quad_boxes": [],
            "groups": [],
            "entries": [],
            "raw": task_payload,
        }

    if isinstance(task_payload, list):
        return _normalize_instances(task_payload)

    if isinstance(task_payload, dict):
        labels = [str(label) for label in task_payload.get("labels", [])]
        scores = [float(score) for score in task_payload.get("scores", [])]
        bboxes = [[float(value) for value in bbox] for bbox in task_payload.get("bboxes", [])]
        quad_boxes = [
            [float(value) for value in quad_box] for quad_box in task_payload.get("quad_boxes", [])
        ]
        text = task_payload.get("text")

        if text is None and labels:
            text = "\n".join(label for label in labels if label).strip() or None

        kind = "quad_boxes" if quad_boxes else "bboxes" if bboxes else "text"
        return {
            "kind": kind,
            "text": text,
            "labels": labels,
            "scores": scores,
            "bboxes": bboxes,
            "quad_boxes": quad_boxes,
            "groups": [],
            "entries": [],
            "raw": task_payload,
        }

    return {
        "kind": "text",
        "text": None,
        "labels": [],
        "scores": [],
        "bboxes": [],
        "quad_boxes": [],
        "groups": [],
        "entries": [],
        "raw": task_payload,
    }


def normalize_classification_output(raw_output: Any) -> dict[str, Any]:
    items = raw_output
    if isinstance(items, list) and items and isinstance(items[0], list):
        items = items[0]
    if isinstance(items, dict):
        items = [items]

    entries = [
        {
            "label": str(item.get("label", "")),
            "score": float(item.get("score", 0.0)),
        }
        for item in (items or [])
        if isinstance(item, dict)
    ]

    return {
        "kind": "classification",
        "text": entries[0]["label"] if entries else None,
        "labels": [entry["label"] for entry in entries],
        "scores": [entry["score"] for entry in entries],
        "bboxes": [],
        "quad_boxes": [],
        "groups": [],
        "entries": entries,
        "raw": raw_output,
    }


def normalize_fill_mask_output(raw_output: Any) -> dict[str, Any]:
    items = raw_output if isinstance(raw_output, list) else [raw_output]
    entries = []

    for item in items:
        if not isinstance(item, dict):
            continue

        token = str(item.get("token_str", "")).strip() or str(item.get("token", ""))
        entries.append(
            {
                "label": token,
                "score": float(item.get("score", 0.0)),
                "sequence": str(item.get("sequence", "")),
            }
        )

    return {
        "kind": "fill_mask",
        "text": entries[0]["sequence"] if entries else None,
        "labels": [entry["label"] for entry in entries],
        "scores": [entry["score"] for entry in entries],
        "bboxes": [],
        "quad_boxes": [],
        "groups": [],
        "entries": entries,
        "raw": raw_output,
    }


def normalize_zero_shot_output(raw_output: Any) -> dict[str, Any]:
    labels = [str(label) for label in raw_output.get("labels", [])]
    scores = [float(score) for score in raw_output.get("scores", [])]
    entries = [{"label": label, "score": score} for label, score in zip(labels, scores, strict=False)]

    return {
        "kind": "zero_shot",
        "text": str(raw_output.get("sequence", "")) or None,
        "labels": labels,
        "scores": scores,
        "bboxes": [],
        "quad_boxes": [],
        "groups": [],
        "entries": entries,
        "raw": raw_output,
    }


def normalize_detr_output(raw_output: dict[str, Any], id_to_label: dict[int, str]) -> dict[str, Any]:
    scores_tensor = raw_output.get("scores")
    labels_tensor = raw_output.get("labels")
    boxes_tensor = raw_output.get("boxes")

    scores = [float(score) for score in (scores_tensor.tolist() if hasattr(scores_tensor, "tolist") else scores_tensor or [])]
    label_ids = [int(label) for label in (labels_tensor.tolist() if hasattr(labels_tensor, "tolist") else labels_tensor or [])]
    boxes = [
        [float(value) for value in box]
        for box in (boxes_tensor.tolist() if hasattr(boxes_tensor, "tolist") else boxes_tensor or [])
    ]
    labels = [id_to_label.get(label_id, str(label_id)) for label_id in label_ids]
    entries = [
        {"label": label, "score": score, "bbox": box}
        for label, score, box in zip(labels, scores, boxes, strict=False)
    ]

    return {
        "kind": "bboxes",
        "text": "\n".join(labels) if labels else None,
        "labels": labels,
        "scores": scores,
        "bboxes": boxes,
        "quad_boxes": [],
        "groups": entries,
        "entries": entries,
        "raw": {
            "scores": scores,
            "labels": labels,
            "boxes": boxes,
        },
    }


def _parse_candidate_labels(value: str | None) -> list[str]:
    if value is None:
        return []

    parts = [item.strip() for item in value.replace("\n", ",").split(",")]
    return [part for part in parts if part]


def _require_text_input(model_label: str, value: str | None) -> str:
    if not value or not value.strip():
        raise HTTPException(status_code=400, detail=f"text_input is required for {model_label}.")
    return value.strip()


def _require_mask_token(text_input: str) -> str:
    mask_count = text_input.count("<mask>")
    if mask_count != 1:
        raise HTTPException(
            status_code=400,
            detail="XLM-RoBERTa Large requires exactly one <mask> token in text_input.",
        )
    return text_input


def _validate_threshold(threshold: float | None, default_value: float) -> float:
    if threshold is None:
        return default_value
    if threshold < 0 or threshold > 1:
        raise HTTPException(status_code=400, detail="threshold must be between 0.0 and 1.0.")
    return threshold


def run_florence_inference(image: Image.Image, task_id: str, text_input: str | None = None) -> dict[str, Any]:
    prompt = _compose_florence_prompt(task_id, text_input)
    spec = MODEL_SPECS_BY_ID[FLORENCE_MODEL_KEY]

    def _invoke(resources: dict[str, Any]) -> dict[str, Any]:
        processor = resources["processor"]
        model = resources["model"]
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch_dtype)
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
        )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        return processor.post_process_generation(
            generated_text,
            task=task_id,
            image_size=(image.width, image.height),
        )

    return _with_model_resources(spec, _invoke)


def run_grammar_classification(text_input: str) -> Any:
    spec = MODEL_SPECS_BY_ID[GRAMMAR_MODEL_KEY]
    return _with_model_resources(spec, lambda runtime: runtime(text_input, top_k=None))


def run_fill_mask(text_input: str) -> Any:
    spec = MODEL_SPECS_BY_ID[XLMR_MODEL_KEY]
    return _with_model_resources(spec, lambda runtime: runtime(text_input, top_k=5))


def run_detr_detection(image: Image.Image, threshold: float) -> dict[str, Any]:
    spec = MODEL_SPECS_BY_ID[DETR_MODEL_KEY]

    def _invoke(resources: dict[str, Any]) -> dict[str, Any]:
        processor = resources["processor"]
        model = resources["model"]
        inputs = processor(images=image, return_tensors="pt").to(device)
        outputs = model(**inputs)
        target_sizes = torch.tensor([[image.height, image.width]], device=model.device)
        return processor.post_process_object_detection(
            outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )[0]

    return _with_model_resources(spec, _invoke)


def run_zero_shot_classification(
    text_input: str, candidate_labels: list[str], multi_label: bool
) -> dict[str, Any]:
    spec = MODEL_SPECS_BY_ID[BART_MODEL_KEY]

    def _invoke(runtime: Any) -> dict[str, Any]:
        return runtime(
            text_input,
            candidate_labels=candidate_labels,
            multi_label=multi_label,
        )

    return _with_model_resources(spec, _invoke)


def execute_analysis(
    *,
    model_id: str,
    image: Image.Image | None = None,
    task: str | None = None,
    text_input: str | None = None,
    threshold: float | None = None,
    candidate_labels: list[str] | None = None,
    multi_label: bool = False,
) -> tuple[TaskSpec | None, dict[str, Any]]:
    spec = MODEL_SPECS_BY_ID.get(model_id)
    if spec is None:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_id}")

    if spec.id == FLORENCE_MODEL_KEY:
        if image is None:
            raise HTTPException(status_code=400, detail="An image is required for Florence-2 Large.")

        task_id = task or DEFAULT_FLORENCE_TASK
        if task_id not in TASKS_BY_ID:
            raise HTTPException(status_code=400, detail=f"Unsupported task: {task_id}")

        raw_result = run_florence_inference(image=image, task_id=task_id, text_input=text_input)
        return TASKS_BY_ID[task_id], normalize_inference_output(task_id, raw_result)

    if spec.id == GRAMMAR_MODEL_KEY:
        text = _require_text_input(spec.label, text_input)
        raw_result = run_grammar_classification(text)
        return None, normalize_classification_output(raw_result)

    if spec.id == XLMR_MODEL_KEY:
        text = _require_mask_token(_require_text_input(spec.label, text_input))
        raw_result = run_fill_mask(text)
        return None, normalize_fill_mask_output(raw_result)

    if spec.id == DETR_MODEL_KEY:
        if image is None:
            raise HTTPException(status_code=400, detail="An image is required for DETR ResNet-50.")

        threshold_value = _validate_threshold(threshold, spec.default_threshold or 0.9)
        raw_result = run_detr_detection(image, threshold_value)

        def _label_map(resources: dict[str, Any]) -> dict[int, str]:
            model = resources["model"]
            return {int(key): value for key, value in model.config.id2label.items()}

        id_to_label = _with_model_resources(spec, _label_map)
        return None, normalize_detr_output(raw_result, id_to_label)

    if spec.id == BART_MODEL_KEY:
        text = _require_text_input(spec.label, text_input)
        parsed_labels = candidate_labels or []
        if not parsed_labels:
            raise HTTPException(
                status_code=400,
                detail="candidate_labels is required for BART Large MNLI.",
            )
        raw_result = run_zero_shot_classification(text, parsed_labels, multi_label)
        return None, normalize_zero_shot_output(raw_result)

    raise HTTPException(status_code=400, detail=f"Unsupported model: {model_id}")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "runtime": {
            "device": device,
            "dtype": str(torch_dtype).replace("torch.", ""),
            "download_on_demand": DOWNLOAD_ON_DEMAND,
            "current_loaded_model_id": _active_model_id,
        },
        "models": [serialize_model(model) for model in MODEL_SPECS],
        "default_image": {
            "exists": DEFAULT_IMAGE.exists(),
            "filename": DEFAULT_IMAGE.name,
        },
    }


@app.get("/models")
async def models():
    return {
        "models": [serialize_model(model) for model in MODEL_SPECS],
        "default_image": {
            "exists": DEFAULT_IMAGE.exists(),
            "filename": DEFAULT_IMAGE.name,
        },
    }


@app.get("/tasks")
async def tasks():
    return {
        "model": serialize_model(MODEL_SPECS_BY_ID[FLORENCE_MODEL_KEY]),
        "tasks": [serialize_task(task) for task in TASKS],
        "sources": {
            "transformers_docs": FLORENCE_DOCS_URL,
            "model_card": MODEL_SPECS_BY_ID[FLORENCE_MODEL_KEY].source_url,
        },
    }


@app.post("/analyze")
async def analyze(
    model_id: str = Form(...),
    file: UploadFile | None = File(default=None),
    task: str | None = Form(default=None),
    use_default: bool = Form(False),
    text_input: str | None = Form(default=None),
    threshold: float | None = Form(default=None),
    candidate_labels: str | None = Form(default=None),
    multi_label: bool = Form(False),
):
    spec = MODEL_SPECS_BY_ID.get(model_id)
    if spec is None:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_id}")

    image: Image.Image | None = None
    image_payload: dict[str, Any] | None = None

    if spec.modality == "image":
        if use_default:
            image = _open_default_image()
            image_payload = {
                "width": image.width,
                "height": image.height,
                "source": "default",
                "filename": DEFAULT_IMAGE.name,
            }
        else:
            if file is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"An uploaded image or use_default=true is required for {spec.label}.",
                )
            contents = await file.read()
            image = _open_uploaded_image(contents)
            image_payload = {
                "width": image.width,
                "height": image.height,
                "source": "upload",
                "filename": file.filename,
            }

    parsed_candidate_labels = _parse_candidate_labels(candidate_labels)
    task_spec, normalized = execute_analysis(
        model_id=model_id,
        image=image,
        task=task,
        text_input=text_input,
        threshold=threshold,
        candidate_labels=parsed_candidate_labels,
        multi_label=multi_label,
    )

    return {
        "model": serialize_model(spec),
        "task": serialize_task(task_spec) if task_spec else None,
        "image": image_payload,
        "result": normalized,
    }


@app.get("/default-image")
async def default_image():
    if not DEFAULT_IMAGE.exists():
        raise HTTPException(status_code=404, detail=f"Default image not found at {DEFAULT_IMAGE}")

    media_type = mimetypes.guess_type(DEFAULT_IMAGE.name)[0] or "application/octet-stream"
    return FileResponse(
        str(DEFAULT_IMAGE),
        media_type=media_type,
        headers={"Cache-Control": "no-store, max-age=0"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
