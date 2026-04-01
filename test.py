from __future__ import annotations

from pathlib import Path

from PIL import Image

from api import DEFAULT_IMAGE, FLORENCE_MODEL_KEY, FLORENCE_REPO_ID, execute_analysis

TASK_PROMPT = "<OD>"
TEXT_INPUT = None
IMAGE_PATH = DEFAULT_IMAGE


def main() -> None:
    image_path = Path(IMAGE_PATH)
    image = Image.open(image_path).convert("RGB")

    print(f"Running {TASK_PROMPT} against {image_path.name} with {FLORENCE_REPO_ID}")
    task_spec, normalized = execute_analysis(
        model_id=FLORENCE_MODEL_KEY,
        image=image,
        task=TASK_PROMPT,
        text_input=TEXT_INPUT,
    )
    print({"task": task_spec.label if task_spec else None, "result": normalized})


if __name__ == "__main__":
    main()
