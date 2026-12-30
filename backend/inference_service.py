"""
Caries segmentation for panoramic radiographs.

Runs the EXP-MLUA-003 E75 student network, exported to ONNX by
``backend/export_onnx.py``, over 21 overlapping 384x384 windows and turns the
stitched probability map into images, regions and a summary for the dashboard.
Uploads are processed in memory and never written to disk.
"""

import base64
import io
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("dental_ai.inference")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "mlua_e75_student.onnx"

MODEL_HEIGHT, MODEL_WIDTH = 768, 1536
PATCH, STRIDE = 384, 192
WINDOWS_PER_RUN = 3  # keeps peak memory low on small hosts

DISPLAY_WIDTH = 1200
MAX_PIXELS = 40_000_000
MIN_ASPECT, MAX_ASPECT = 1.4, 3.2  # panoramic radiographs are about twice as wide as tall
MAX_COLOUR_SPREAD = 18.0  # radiographs are gray; photos are not

# Areas are measured on a 1200x600 reference grid so that the rule does not
# depend on the resolution of the upload.
REFERENCE_AREA = 1200 * 600
MIN_REGION_AREA = 12
MODERATE_AREA = 250
EXTENSIVE_AREA = 600
MODERATE_AREA_PERCENT = 0.80
EXTENSIVE_AREA_PERCENT = 1.80
MAX_REGIONS = 15


class InvalidRadiograph(ValueError):
    """The upload cannot be analyzed. The message is safe to show to the user."""


def _read_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as handle:
            if handle.width * handle.height > MAX_PIXELS:
                raise InvalidRadiograph("This image is too large. Use one under 40 megapixels.")
            if handle.mode.startswith("I") or handle.mode == "F":  # 16-bit and float scans
                raw = np.asarray(handle, dtype=np.float32)
                low, high = float(raw.min()), float(raw.max())
                scaled = (raw - low) / max(high - low, 1e-6) * 255.0
                return Image.fromarray(scaled.astype(np.uint8))
            return ImageOps.exif_transpose(handle).convert("RGB")
    except InvalidRadiograph:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidRadiograph("This file could not be read as an image. Use PNG, JPG, TIFF or BMP.") from exc


def _check_is_panoramic(image: Image.Image) -> None:
    aspect = image.width / image.height
    if not MIN_ASPECT <= aspect <= MAX_ASPECT:
        raise InvalidRadiograph(
            "This does not look like a panoramic radiograph. The model needs a full panoramic image, "
            "about twice as wide as it is tall."
        )
    if image.mode == "RGB":
        small = np.asarray(image.resize((128, 64)), dtype=np.float32)
        if float((small.max(axis=2) - small.min(axis=2)).mean()) > MAX_COLOUR_SPREAD:
            raise InvalidRadiograph("This looks like a colour photo. Upload a grayscale panoramic radiograph.")


def _data_url(image: Image.Image, fmt: str) -> str:
    buffer = io.BytesIO()
    options = {"quality": 90} if fmt == "JPEG" else {"optimize": True}
    image.save(buffer, format=fmt, **options)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"


def label_regions(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Group touching mask pixels (8-connected). Returns the (rows, cols) of each group.

    Works on horizontal runs joined with union-find, which avoids a SciPy
    dependency for one function.
    """
    parent: List[int] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    runs: List[Tuple[int, int, int]] = []
    previous: List[int] = []
    for row in np.flatnonzero(mask.any(axis=1)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[row].astype(np.int8), [0]))))
        current = []
        for start, stop in zip(edges[::2].tolist(), edges[1::2].tolist()):
            index = len(runs)
            runs.append((int(row), start, stop))
            parent.append(index)
            for other in previous:
                other_row, other_start, other_stop = runs[other]
                if other_row == row - 1 and other_start <= stop and start <= other_stop:
                    parent[find(index)] = find(other)
            current.append(index)
        previous = current

    groups: Dict[int, List[Tuple[int, int, int]]] = {}
    for index, run in enumerate(runs):
        groups.setdefault(find(index), []).append(run)
    return [
        (
            np.concatenate([np.full(stop - start, row) for row, start, stop in members]),
            np.concatenate([np.arange(start, stop) for _, start, stop in members]),
        )
        for members in groups.values()
    ]


def _locate(x: float, y: float) -> Tuple[str, str]:
    """Approximate quadrant and FDI tooth range from position alone (0..1 coordinates).

    The left side of a panoramic image is the patient's right side.
    """
    upper, patient_right = y < 0.5, x < 0.5
    quadrant = {(True, True): 1, (True, False): 2, (False, False): 3, (False, True): 4}[(upper, patient_right)]
    from_midline = abs(x - 0.5)
    first, last = (7, 8) if from_midline > 0.25 else (5, 6) if from_midline > 0.14 else (1, 4)
    name = f"{'Upper' if upper else 'Lower'} {'Right' if patient_right else 'Left'}"
    return name, f"{quadrant}{first}-{quadrant}{last}"


def _region_stage(area: float) -> Tuple[int, str]:
    if area >= EXTENSIVE_AREA:
        return 3, "Deep Dentin / Pulp (D3)"
    if area >= MODERATE_AREA:
        return 2, "Dentin (D1/D2)"
    return 1, "Enamel (E1/E2)"


CASE_STAGES = {
    0: ("Stage 0", "No Candidate Regions", "No region exceeded the detection threshold.", "emerald",
        "NO CARIES DETECTED",
        "The model flagged no regions at this threshold. This does not rule out caries. Continue routine dental examinations."),
    1: ("Level 1", "Suspected Early Caries", "Only small candidate regions were flagged.", "yellow",
        "SUSPECTED EARLY CARIES", "Clinical correlation is recommended."),
    2: ("Level 2", "Moderate Caries", "A medium-sized candidate region, or a moderate total area, was flagged.", "orange",
        "SUSPECTED MODERATE CARIES", "Clinical restorative correlation is recommended."),
    3: ("Level 3", "Extensive Caries", "A large candidate region, or a large total area, was flagged.", "red",
        "SUSPECTED EXTENSIVE CARIES", "Prompt clinical evaluation and vitality testing are recommended."),
}


class InferenceService:
    """Loads the network on first use and keeps it for later requests."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self._model_path = model_path
        self._session = None
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return self._model_path.is_file()

    def _load(self):
        with self._lock:
            if self._session is None:
                if not self.is_available():
                    raise FileNotFoundError(self._model_path)
                import onnxruntime as ort

                ort.disable_telemetry_events()
                options = ort.SessionOptions()
                options.enable_cpu_mem_arena = False
                self._session = ort.InferenceSession(
                    str(self._model_path), options, providers=["CPUExecutionProvider"]
                )
                logger.info("Loaded %s", self._model_path.name)
            return self._session

    def predict(self, gray: np.ndarray) -> np.ndarray:
        """Caries probability for every pixel of a 768x1536 image scaled to 0..1."""
        session = self._load()
        origins = [
            (top, left)
            for top in range(0, MODEL_HEIGHT - PATCH + 1, STRIDE)
            for left in range(0, MODEL_WIDTH - PATCH + 1, STRIDE)
        ]
        total = np.zeros((MODEL_HEIGHT, MODEL_WIDTH), dtype=np.float32)
        hits = np.zeros_like(total)
        for first in range(0, len(origins), WINDOWS_PER_RUN):
            group = origins[first:first + WINDOWS_PER_RUN]
            batch = np.stack([gray[t:t + PATCH, l:l + PATCH] for t, l in group])[:, None].astype(np.float32)
            logits = session.run(None, {"image": batch})[0][:, 0]
            for window, (top, left) in zip(1.0 / (1.0 + np.exp(-logits)), group):
                total[top:top + PATCH, left:left + PATCH] += window
                hits[top:top + PATCH, left:left + PATCH] += 1
        return total / hits

    def analyze(self, data: bytes, filename: Optional[str], threshold: float = 0.5) -> Dict[str, Any]:
        started = time.perf_counter()
        threshold = min(max(float(threshold), 0.05), 0.95)
        image = _read_image(data)
        _check_is_panoramic(image)

        gray = image.convert("L").resize((MODEL_WIDTH, MODEL_HEIGHT), Image.BILINEAR)
        probability = self.predict(np.asarray(gray, dtype=np.float32) / 255.0)

        width = min(image.width, DISPLAY_WIDTH)
        height = max(1, round(image.height * width / image.width))
        shown = image.convert("RGB").resize((width, height), Image.LANCZOS)
        heat = np.asarray(Image.fromarray(probability).resize((width, height), Image.BILINEAR))
        mask = heat >= threshold

        findings, highest_stage = self._describe(mask, heat)
        area_percent = 100.0 * float(mask.mean())
        if area_percent >= EXTENSIVE_AREA_PERCENT:
            highest_stage = 3
        elif area_percent >= MODERATE_AREA_PERCENT:
            highest_stage = max(highest_stage, 2)
        level, title, description, colour, headline, advice = CASE_STAGES[highest_stage]
        confidences = [f["confidence"] for f in findings]
        now = datetime.now(timezone.utc)
        case_id = f"CA-{now:%y%m%d}-{uuid.uuid4().hex[:6].upper()}"

        return {
            "id": case_id,
            "timestamp": f"{now:%Y-%m-%d %H:%M:%S}",
            "filename": filename or "radiograph",
            "patientPseudoId": f"PT-{case_id[-6:]}",
            "imageWidth": width,
            "imageHeight": height,
            "originalImageUrl": _data_url(shown, "JPEG"),
            "segmentationOverlayUrl": _data_url(self._overlay(shown, mask), "JPEG"),
            "binaryMaskUrl": _data_url(Image.fromarray(mask.astype(np.uint8) * 255), "PNG"),
            "overallFinding": headline,
            "stage": {"level": level, "title": title, "description": description, "color": colour},
            "summary": {
                "totalAreaPx": sum(f["pixelArea"] for f in findings),
                "affectedAreaPercent": round(area_percent, 3),
                "totalLesions": len(findings),
                "meanConfidence": round(sum(confidences) / len(confidences), 2) if confidences else 0.0,
                "highestConfidence": max(confidences, default=0.0),
                "regionsRequiringReview": len(findings),
            },
            "findings": findings,
            "threshold": threshold,
            "clinicalRecommendation": advice,
            "inferenceTimeMs": int((time.perf_counter() - started) * 1000),
        }

    @staticmethod
    def _overlay(shown: Image.Image, mask: np.ndarray) -> Image.Image:
        pixels = np.asarray(shown, dtype=np.float32).copy()
        pixels[mask] = pixels[mask] * 0.45 + np.array([34, 211, 238], dtype=np.float32) * 0.55
        return Image.fromarray(pixels.astype(np.uint8))

    @staticmethod
    def _describe(mask: np.ndarray, heat: np.ndarray) -> Tuple[List[Dict[str, Any]], int]:
        """Describe each region, largest first, and drop specks from ``mask`` in place."""
        height, width = mask.shape
        to_reference = REFERENCE_AREA / mask.size
        regions = []
        for rows, cols in label_regions(mask):
            if rows.size * to_reference < MIN_REGION_AREA:
                mask[rows, cols] = False
            else:
                regions.append((rows, cols))
        regions.sort(key=lambda region: region[0].size, reverse=True)
        for rows, cols in regions[MAX_REGIONS:]:
            mask[rows, cols] = False

        findings, highest = [], 0
        for number, (rows, cols) in enumerate(regions[:MAX_REGIONS], start=1):
            stage, depth = _region_stage(rows.size * to_reference)
            highest = max(highest, stage)
            top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
            quadrant, teeth = _locate((left + right) / 2 / width, (top + bottom) / 2 / height)
            findings.append({
                "id": f"L{number}",
                "lesionNumber": f"L{number}",
                "toothNumberFDI": teeth,
                "location": quadrant,
                "depth": depth,
                "confidence": round(float(heat[rows, cols].mean()), 2),
                "pixelArea": round(rows.size * to_reference),  # on the reference grid, like the stage limits
                "areaPercent": round(100.0 * rows.size / mask.size, 3),
                "stage": f"Stage {stage}",
                # x, y, width, height on the 600x300 grid the dashboard draws on
                "bbox": [
                    round(float(left) / width * 600, 1), round(float(top) / height * 300, 1),
                    round(float(right - left) / width * 600, 1), round(float(bottom - top) / height * 300, 1),
                ],
                "clinicalRecommendation": "Targeted clinical examination and visual-tactile assessment.",
            })
        return findings, highest


inference_service = InferenceService()
