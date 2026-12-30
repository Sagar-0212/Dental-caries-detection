"""Tests for the upload endpoint and the region measurements. Run: pytest backend/test_inference.py"""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.inference_service import InferenceService, inference_service, label_regions
from backend.main import MAX_UPLOAD_BYTES, app

client = TestClient(app)
SAMPLE = "frontend/public/samples/sample-1.jpg"


def png(array) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def upload(data: bytes, **form):
    return client.post("/api/analyze", files={"file": ("xray.png", data, "image/png")}, data=form)


def test_labels_join_diagonals_and_u_shapes():
    mask = np.array(
        [[1, 0, 1, 0, 0],
         [1, 1, 1, 0, 0],
         [0, 0, 0, 1, 0],
         [0, 0, 0, 0, 0],
         [1, 0, 0, 0, 1]], dtype=bool)
    assert sorted(rows.size for rows, _ in label_regions(mask)) == [1, 1, 6]
    assert label_regions(np.zeros((4, 4), dtype=bool)) == []


def test_labels_match_scipy_on_random_masks():
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    for density in (0.1, 0.3, 0.5):
        mask = rng.random((120, 200)) < density
        labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
        expected = sorted(np.bincount(labels.ravel())[1:].tolist())
        assert sorted(rows.size for rows, _ in label_regions(mask)) == expected
        assert count == len(expected)


def test_specks_are_dropped_and_stage_follows_area():
    mask = np.zeros((600, 1200), dtype=bool)
    mask[10:12, 10:12] = True  # 4 px: dropped
    mask[100:120, 100:120] = True  # 400 px: stage 2, patient's upper right
    mask[400:430, 900:930] = True  # 900 px: stage 3, patient's lower left
    findings, highest = InferenceService._describe(mask, np.full(mask.shape, 0.8, dtype=np.float32))
    assert [f["stage"] for f in findings] == ["Stage 3", "Stage 2"]
    assert [f["location"] for f in findings] == ["Lower Left", "Upper Right"]
    assert findings[1]["bbox"] == [50.0, 50.0, 10.0, 10.0]
    assert highest == 3 and mask.sum() == 1300


def test_real_radiograph_end_to_end():
    with open(SAMPLE, "rb") as handle:
        response = upload(handle.read(), threshold="0.5")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["summary"]["totalLesions"] == len(body["findings"]) > 0
    assert body["summary"]["totalAreaPx"] == sum(f["pixelArea"] for f in body["findings"])
    assert body["originalImageUrl"].startswith("data:image/jpeg;base64,")
    assert len(response.content) < 4_500_000


def test_blank_image_has_no_findings():
    body = upload(png(np.zeros((400, 800), dtype=np.uint8))).json()
    assert body["findings"] == [] and body["stage"]["level"] == "Stage 0"


def test_16_bit_scan_is_accepted():
    ramp = np.tile(np.linspace(0, 65535, 800, dtype=np.uint16), (400, 1))
    assert upload(png(ramp)).status_code == 200


@pytest.mark.parametrize("data", [
    b"not an image",
    png(np.zeros((500, 500), dtype=np.uint8)),
    png(np.tile(np.array([200, 60, 40], dtype=np.uint8), (400, 800, 1))),
])
def test_unusable_uploads_are_refused(data):
    response = upload(data)
    assert response.status_code == 422 and response.json()["detail"]


def test_limits_and_missing_model(monkeypatch, tmp_path):
    assert upload(b"0" * (MAX_UPLOAD_BYTES + 1)).status_code == 413
    assert upload(png(np.zeros((400, 800), dtype=np.uint8)), threshold="7").status_code == 422
    monkeypatch.setattr(inference_service, "_session", None)
    monkeypatch.setattr(inference_service, "_model_path", tmp_path / "missing.onnx")
    assert upload(png(np.zeros((400, 800), dtype=np.uint8))).status_code == 503
