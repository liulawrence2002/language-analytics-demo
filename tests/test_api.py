from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import api


def make_test_image_bytes() -> bytes:
    image = Image.new("RGB", (32, 24), color=(17, 24, 39))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class DummyDetrRuntime:
    class Config:
        id2label = {1: "person", 3: "car"}

    config = Config()


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(api.app)
        api._active_model_id = None
        api._active_resources = None
        api._loading_model_id = None
        for model_id in api.MODEL_ERRORS:
            api.MODEL_ERRORS[model_id] = None

    def test_health_reports_multi_model_runtime(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("current_loaded_model_id", payload["runtime"])
        model_ids = {model["id"] for model in payload["models"]}
        self.assertEqual(
            model_ids,
            {
                api.FLORENCE_MODEL_KEY,
                api.GRAMMAR_MODEL_KEY,
                api.XLMR_MODEL_KEY,
                api.DETR_MODEL_KEY,
                api.BART_MODEL_KEY,
            },
        )

    def test_models_endpoint_returns_all_supported_models(self) -> None:
        response = self.client.get("/models")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        model_ids = {model["id"] for model in payload["models"]}
        self.assertIn(api.FLORENCE_MODEL_KEY, model_ids)
        self.assertIn(api.GRAMMAR_MODEL_KEY, model_ids)
        self.assertIn(api.XLMR_MODEL_KEY, model_ids)
        self.assertIn(api.DETR_MODEL_KEY, model_ids)
        self.assertIn(api.BART_MODEL_KEY, model_ids)

    def test_tasks_endpoint_remains_florence_scoped(self) -> None:
        response = self.client.get("/tasks")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        task_ids = {task["id"] for task in payload["tasks"]}
        self.assertEqual(payload["model"]["id"], api.FLORENCE_MODEL_KEY)
        self.assertIn("<MORE_DETAILED_CAPTION>", task_ids)
        self.assertIn("<OCR_WITH_REGION>", task_ids)
        self.assertIn("<CAPTION_TO_PHRASE_GROUNDING>", task_ids)

    def test_default_image_endpoint_serves_current_default_asset(self) -> None:
        response = self.client.get("/default-image")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.headers["cache-control"], "no-store, max-age=0")
        self.assertEqual(response.content, api.DEFAULT_IMAGE.read_bytes())

    def test_analyze_rejects_invalid_image_uploads(self) -> None:
        response = self.client.post(
            "/analyze",
            data={"model_id": api.FLORENCE_MODEL_KEY, "task": "<OD>"},
            files={"file": ("broken.txt", b"not-an-image", "text/plain")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("valid image", response.json()["detail"])

    def test_phrase_grounding_requires_text_input(self) -> None:
        response = self.client.post(
            "/analyze",
            data={
                "model_id": api.FLORENCE_MODEL_KEY,
                "task": "<CAPTION_TO_PHRASE_GROUNDING>",
            },
            files={"file": ("scene.png", make_test_image_bytes(), "image/png")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("text_input", response.json()["detail"])

    def test_florence_analyze_normalizes_bbox_results(self) -> None:
        mocked_output = {
            "<OD>": [
                {"bbox": [1, 2, 3, 4], "cat_name": "car"},
                {"bbox": [5, 6, 7, 8], "cat_name": "road"},
            ]
        }

        with patch("api.run_florence_inference", return_value=mocked_output):
            response = self.client.post(
                "/analyze",
                data={"model_id": api.FLORENCE_MODEL_KEY, "task": "<OD>"},
                files={"file": ("scene.png", make_test_image_bytes(), "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["task"]["id"], "<OD>")
        self.assertEqual(payload["result"]["labels"], ["car", "road"])
        self.assertEqual(payload["result"]["kind"], "bboxes")

    def test_grammar_analyze_returns_classification_output(self) -> None:
        mocked_output = [
            {"label": "grammatical", "score": 0.91},
            {"label": "ungrammatical", "score": 0.09},
        ]

        with patch("api.run_grammar_classification", return_value=mocked_output):
            response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.GRAMMAR_MODEL_KEY,
                    "text_input": "These release notes are cleaner than the draft.",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model"]["id"], api.GRAMMAR_MODEL_KEY)
        self.assertEqual(payload["result"]["kind"], "classification")
        self.assertEqual(payload["result"]["labels"][0], "grammatical")

    def test_xlmr_requires_exactly_one_mask_token(self) -> None:
        response = self.client.post(
            "/analyze",
            data={
                "model_id": api.XLMR_MODEL_KEY,
                "text_input": "Paris is beautiful in spring.",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("<mask>", response.json()["detail"])

    def test_detr_analyze_normalizes_boxes(self) -> None:
        mocked_output = {
            "scores": [0.98, 0.77],
            "labels": [3, 1],
            "boxes": [[1.0, 2.0, 30.0, 40.0], [5.0, 6.0, 18.0, 24.0]],
        }

        with (
            patch("api.run_detr_detection", return_value=mocked_output),
            patch(
                "api._with_model_resources",
                side_effect=lambda spec, callback: callback({"model": DummyDetrRuntime()}),
            ),
        ):
            response = self.client.post(
                "/analyze",
                data={"model_id": api.DETR_MODEL_KEY, "use_default": "true", "threshold": "0.9"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["result"]["kind"], "bboxes")
        self.assertEqual(payload["result"]["labels"], ["car", "person"])
        self.assertEqual(payload["result"]["bboxes"][0], [1.0, 2.0, 30.0, 40.0])

    def test_bart_requires_candidate_labels(self) -> None:
        response = self.client.post(
            "/analyze",
            data={
                "model_id": api.BART_MODEL_KEY,
                "text_input": "The operations team needs help triaging tickets.",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("candidate_labels", response.json()["detail"])

    def test_model_manager_switches_loaded_model(self) -> None:
        specs = [
            api.MODEL_SPECS_BY_ID[api.FLORENCE_MODEL_KEY],
            api.MODEL_SPECS_BY_ID[api.BART_MODEL_KEY],
        ]

        with patch(
            "api._load_runtime_resources",
            side_effect=[{"model": "florence"}, {"model": "bart"}],
        ):
            api._with_model_resources(specs[0], lambda resources: resources["model"])
            api._with_model_resources(specs[1], lambda resources: resources["model"])

        response = self.client.get("/health")
        payload = response.json()

        self.assertEqual(payload["runtime"]["current_loaded_model_id"], api.BART_MODEL_KEY)
        runtime_by_id = {model["id"]: model for model in payload["models"]}
        self.assertEqual(runtime_by_id[api.BART_MODEL_KEY]["state"], "ready")


if __name__ == "__main__":
    unittest.main()
