from __future__ import annotations

import io
import unittest
from unittest.mock import Mock, patch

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

    def test_xlmr_analyze_returns_fill_mask_output(self) -> None:
        mocked_output = [
            {
                "score": 0.85,
                "token": 7270,
                "token_str": "Paris",
                "sequence": "The capital of France is Paris .",
            },
            {
                "score": 0.03,
                "token": 99839,
                "token_str": "Lyon",
                "sequence": "The capital of France is Lyon .",
            },
        ]

        with patch("api.run_fill_mask", return_value=mocked_output):
            response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.XLMR_MODEL_KEY,
                    "text_input": "The capital of France is <mask>.",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model"]["id"], api.XLMR_MODEL_KEY)
        self.assertEqual(payload["result"]["kind"], "fill_mask")
        self.assertEqual(payload["result"]["labels"][0], "Paris")
        self.assertEqual(payload["result"]["text"], "The capital of France is Paris .")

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

    def test_bart_analyze_returns_zero_shot_output(self) -> None:
        mocked_output = {
            "sequence": "The operations team needs help triaging tickets.",
            "labels": ["support", "sales", "engineering"],
            "scores": [0.94, 0.05, 0.01],
        }

        with patch("api.run_zero_shot_classification", return_value=mocked_output):
            response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.BART_MODEL_KEY,
                    "text_input": "The operations team needs help triaging tickets.",
                    "candidate_labels": "support, sales, engineering",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model"]["id"], api.BART_MODEL_KEY)
        self.assertEqual(payload["result"]["kind"], "zero_shot")
        self.assertEqual(payload["result"]["labels"][0], "support")

    def test_runtime_exception_returns_structured_json_error(self) -> None:
        broken_runtime = lambda *_args, **_kwargs: (_ for _ in ()).throw(TypeError("kaboom"))

        with patch("api._load_runtime_resources", return_value=broken_runtime):
            response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.GRAMMAR_MODEL_KEY,
                    "text_input": "This release notes is cleaner than the draft.",
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertIn("execution failed", response.json()["detail"])
        self.assertIn("kaboom", response.json()["detail"])
        self.assertEqual(api.MODEL_ERRORS[api.GRAMMAR_MODEL_KEY], "kaboom")

    def test_model_error_state_clears_after_successful_retry(self) -> None:
        runtime = Mock(
            side_effect=[
                TypeError("kaboom"),
                [
                    {"label": "grammatical", "score": 0.88},
                    {"label": "ungrammatical", "score": 0.12},
                ],
            ]
        )

        with patch("api._load_runtime_resources", return_value=runtime):
            first_response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.GRAMMAR_MODEL_KEY,
                    "text_input": "This release notes is cleaner than the draft.",
                },
            )

            self.assertEqual(first_response.status_code, 500)

            first_health = self.client.get("/health").json()
            first_runtime_by_id = {model["id"]: model for model in first_health["models"]}
            self.assertEqual(first_runtime_by_id[api.GRAMMAR_MODEL_KEY]["state"], "error")
            self.assertEqual(first_runtime_by_id[api.GRAMMAR_MODEL_KEY]["error"], "kaboom")

            second_response = self.client.post(
                "/analyze",
                data={
                    "model_id": api.GRAMMAR_MODEL_KEY,
                    "text_input": "These release notes are cleaner than the draft.",
                },
            )

        self.assertEqual(second_response.status_code, 200)
        second_health = self.client.get("/health").json()
        second_runtime_by_id = {model["id"]: model for model in second_health["models"]}
        self.assertEqual(second_runtime_by_id[api.GRAMMAR_MODEL_KEY]["state"], "ready")
        self.assertIsNone(second_runtime_by_id[api.GRAMMAR_MODEL_KEY]["error"])

    def test_florence_loader_allows_hub_fetch_when_download_on_demand_enabled(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.FLORENCE_MODEL_KEY]
        processor = object()
        raw_model = Mock()
        moved_model = object()
        raw_model.to.return_value = moved_model

        with (
            patch.object(api, "LOCAL_FILES_ONLY", False),
            patch("api._is_model_cached", return_value=True),
            patch("api.AutoProcessor.from_pretrained", return_value=processor) as mock_processor,
            patch("api.AutoModelForCausalLM.from_pretrained", return_value=raw_model) as mock_model,
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, {"model": moved_model, "processor": processor})
        mock_model.assert_called_once_with(
            spec.repo_id,
            torch_dtype=api.torch_dtype,
            trust_remote_code=True,
            local_files_only=False,
        )
        mock_processor.assert_called_once_with(
            spec.repo_id,
            trust_remote_code=True,
            local_files_only=False,
        )
        raw_model.to.assert_called_once_with(api.device)

    def test_detr_loader_allows_hub_fetch_when_download_on_demand_enabled(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.DETR_MODEL_KEY]
        processor = object()
        raw_model = Mock()
        moved_model = object()
        raw_model.to.return_value = moved_model

        with (
            patch.object(api, "LOCAL_FILES_ONLY", False),
            patch("api._is_model_cached", return_value=True),
            patch("api.AutoImageProcessor.from_pretrained", return_value=processor) as mock_processor,
            patch("api.AutoModelForObjectDetection.from_pretrained", return_value=raw_model) as mock_model,
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, {"model": moved_model, "processor": processor})
        mock_processor.assert_called_once_with(spec.repo_id, local_files_only=False)
        mock_model.assert_called_once_with(
            spec.repo_id,
            local_files_only=False,
            use_pretrained_backbone=False,
        )
        raw_model.to.assert_called_once_with(api.device)

    def test_grammar_loader_allows_hub_fetch_when_download_on_demand_enabled(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.GRAMMAR_MODEL_KEY]
        tokenizer = object()
        model = object()

        with (
            patch.object(api, "LOCAL_FILES_ONLY", False),
            patch("api._is_model_cached", return_value=True),
            patch("api.AutoTokenizer.from_pretrained", return_value=tokenizer) as mock_tokenizer,
            patch(
                "api.AutoModelForSequenceClassification.from_pretrained",
                return_value=model,
            ) as mock_model,
            patch("api.pipeline", return_value="grammar-runtime") as mock_pipeline,
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, "grammar-runtime")
        mock_tokenizer.assert_called_once_with(spec.repo_id, local_files_only=False)
        mock_model.assert_called_once_with(spec.repo_id, local_files_only=False)
        self.assertEqual(mock_pipeline.call_args.args[0], "text-classification")
        self.assertIs(mock_pipeline.call_args.kwargs["model"], model)
        self.assertIs(mock_pipeline.call_args.kwargs["tokenizer"], tokenizer)
        self.assertEqual(mock_pipeline.call_args.kwargs["device"], api.pipeline_device)
        self.assertNotIn("local_files_only", mock_pipeline.call_args.kwargs)

    def test_xlmr_loader_allows_hub_fetch_when_download_on_demand_enabled(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.XLMR_MODEL_KEY]
        tokenizer = object()
        model = object()

        with (
            patch.object(api, "LOCAL_FILES_ONLY", False),
            patch("api._is_model_cached", return_value=True),
            patch("api.AutoTokenizer.from_pretrained", return_value=tokenizer) as mock_tokenizer,
            patch("api.AutoModelForMaskedLM.from_pretrained", return_value=model) as mock_model,
            patch("api.pipeline", return_value="fill-mask-runtime") as mock_pipeline,
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, "fill-mask-runtime")
        mock_tokenizer.assert_called_once_with(spec.repo_id, local_files_only=False)
        mock_model.assert_called_once_with(spec.repo_id, local_files_only=False)
        self.assertEqual(mock_pipeline.call_args.args[0], "fill-mask")
        self.assertIs(mock_pipeline.call_args.kwargs["model"], model)
        self.assertIs(mock_pipeline.call_args.kwargs["tokenizer"], tokenizer)
        self.assertEqual(mock_pipeline.call_args.kwargs["device"], api.pipeline_device)
        self.assertNotIn("local_files_only", mock_pipeline.call_args.kwargs)

    def test_bart_loader_allows_hub_fetch_when_download_on_demand_enabled(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.BART_MODEL_KEY]
        tokenizer = object()
        model = object()

        with (
            patch.object(api, "LOCAL_FILES_ONLY", False),
            patch("api._is_model_cached", return_value=True),
            patch("api.AutoTokenizer.from_pretrained", return_value=tokenizer) as mock_tokenizer,
            patch(
                "api.AutoModelForSequenceClassification.from_pretrained",
                return_value=model,
            ) as mock_model,
            patch("api.pipeline", return_value="zero-shot-runtime") as mock_pipeline,
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, "zero-shot-runtime")
        mock_tokenizer.assert_called_once_with(spec.repo_id, local_files_only=False)
        mock_model.assert_called_once_with(spec.repo_id, local_files_only=False)
        self.assertEqual(mock_pipeline.call_args.args[0], "zero-shot-classification")
        self.assertIs(mock_pipeline.call_args.kwargs["model"], model)
        self.assertIs(mock_pipeline.call_args.kwargs["tokenizer"], tokenizer)
        self.assertEqual(mock_pipeline.call_args.kwargs["device"], api.pipeline_device)
        self.assertNotIn("local_files_only", mock_pipeline.call_args.kwargs)

    def test_explicit_offline_mode_still_uses_local_files_only(self) -> None:
        spec = api.MODEL_SPECS_BY_ID[api.GRAMMAR_MODEL_KEY]
        tokenizer = object()
        model = object()

        with (
            patch.object(api, "LOCAL_FILES_ONLY", True),
            patch("api.AutoTokenizer.from_pretrained", return_value=tokenizer) as mock_tokenizer,
            patch(
                "api.AutoModelForSequenceClassification.from_pretrained",
                return_value=model,
            ) as mock_model,
            patch("api.pipeline", return_value="grammar-runtime"),
        ):
            runtime = api._load_runtime_resources(spec)

        self.assertEqual(runtime, "grammar-runtime")
        mock_tokenizer.assert_called_once_with(spec.repo_id, local_files_only=True)
        mock_model.assert_called_once_with(spec.repo_id, local_files_only=True)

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
