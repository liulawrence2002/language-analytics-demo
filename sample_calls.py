"""
Sample script demonstrating how to call each of the five models
exposed by the Vision Model Demo API (api.py).

Start the server first:
    python api.py          # runs on http://localhost:8001
"""

import requests

API_BASE = "http://localhost:8001"


# ── 1. Florence-2 Large (image tasks: captioning, OCR, object detection, grounding) ──

def sample_florence_default_image():
    """Run Florence-2 on the built-in default image with Object Detection."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "florence-2-large",
            "task": "<OD>",
            "use_default": True,
        },
    )
    print("=== Florence-2: Object Detection (default image) ===")
    print(response.json())


def sample_florence_upload():
    """Run Florence-2 on an uploaded image with Detailed Caption."""
    with open("default-image.jpg", "rb") as f:
        response = requests.post(
            f"{API_BASE}/analyze",
            data={
                "model_id": "florence-2-large",
                "task": "<DETAILED_CAPTION>",
            },
            files={"file": ("photo.jpg", f, "image/jpeg")},
        )
    print("=== Florence-2: Detailed Caption (uploaded image) ===")
    print(response.json())


def sample_florence_phrase_grounding():
    """Run Florence-2 phrase grounding — requires text_input."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "florence-2-large",
            "task": "<CAPTION_TO_PHRASE_GROUNDING>",
            "text_input": "A green car parked in front of a yellow building.",
            "use_default": True,
        },
    )
    print("=== Florence-2: Phrase Grounding ===")
    print(response.json())


# ── 2. Snowflake Arctic XS Grammar Classifier ──

def sample_grammar_classification():
    """Classify whether a sentence is grammatically correct."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "snowflake-arctic-xs-grammar-classifier",
            "text_input": "She don't like going to the store.",
        },
    )
    print("=== Grammar Classifier ===")
    print(response.json())


# ── 3. XLM-RoBERTa Large (fill-mask) ──

def sample_fill_mask():
    """Predict the masked token in a sentence. Exactly one <mask> is required."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "xlm-roberta-large",
            "text_input": "Paris is the <mask> of France.",
        },
    )
    print("=== XLM-RoBERTa: Fill Mask ===")
    print(response.json())


# ── 4. DETR ResNet-50 (object detection) ──

def sample_detr_default_image():
    """Run DETR object detection on the default image with a confidence threshold."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "detr-resnet-50",
            "use_default": True,
            "threshold": 0.9,
        },
    )
    print("=== DETR ResNet-50: Object Detection (default image) ===")
    print(response.json())


def sample_detr_upload():
    """Run DETR on an uploaded image."""
    with open("default-image.jpg", "rb") as f:
        response = requests.post(
            f"{API_BASE}/analyze",
            data={
                "model_id": "detr-resnet-50",
                "threshold": 0.8,
            },
            files={"file": ("photo.jpg", f, "image/jpeg")},
        )
    print("=== DETR ResNet-50: Object Detection (uploaded image) ===")
    print(response.json())


# ── 5. BART Large MNLI (zero-shot classification) ──

def sample_zero_shot_classification():
    """Classify text against user-provided candidate labels."""
    response = requests.post(
        f"{API_BASE}/analyze",
        data={
            "model_id": "bart-large-mnli",
            "text_input": "The new iPhone was released with a stunning display and improved battery life.",
            "candidate_labels": "technology, sports, politics, entertainment",
            "multi_label": False,
        },
    )
    print("=== BART Large MNLI: Zero-Shot Classification ===")
    print(response.json())


# ── Bonus: utility endpoints ──

def sample_health():
    """Check server health and which model is currently loaded."""
    response = requests.get(f"{API_BASE}/health")
    print("=== Health Check ===")
    print(response.json())


def sample_list_models():
    """List all available models and their runtime state."""
    response = requests.get(f"{API_BASE}/models")
    print("=== Available Models ===")
    for model in response.json()["models"]:
        print(f"  {model['id']:40s}  state={model['state']}")


def sample_list_tasks():
    """List Florence-2 task catalog."""
    response = requests.get(f"{API_BASE}/tasks")
    print("=== Florence-2 Tasks ===")
    for task in response.json()["tasks"]:
        print(f"  {task['id']:40s}  {task['label']}")


# ── Run all samples ──

if __name__ == "__main__":
    print("\n--- Utility Endpoints ---\n")
    sample_health()
    sample_list_models()
    sample_list_tasks()

    print("\n--- 1. Florence-2 Large ---\n")
    sample_florence_default_image()
    # sample_florence_upload()          # uncomment if you have an image file
    # sample_florence_phrase_grounding() # uncomment to try grounding

    print("\n--- 2. Grammar Classifier ---\n")
    sample_grammar_classification()

    print("\n--- 3. XLM-RoBERTa Fill-Mask ---\n")
    sample_fill_mask()

    print("\n--- 4. DETR ResNet-50 ---\n")
    sample_detr_default_image()
    # sample_detr_upload()              # uncomment if you have an image file

    print("\n--- 5. BART Zero-Shot Classification ---\n")
    sample_zero_shot_classification()
