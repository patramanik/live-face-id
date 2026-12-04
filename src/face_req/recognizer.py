"""Person enrollment gallery and SFace recognition engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

import cv2
import numpy as np

from face_req.antispoof import SpoofDetector, SpoofPrediction
from face_req.detectors.base import Detection
from face_req.models import resolve_model_path


DEFAULT_MATCH_THRESHOLD = 0.363
_MAX_ENROLL_SIDE = 1600


class SpoofDetectedError(ValueError):
    """Raised when an uploaded photo fails the anti-spoofing check."""

    def __init__(self, message: str, prediction: SpoofPrediction) -> None:
        super().__init__(message)
        self.prediction = prediction


@dataclass(frozen=True, slots=True)
class EnrolledPerson:
    """Registered person record stored in the local gallery."""

    person_id: str
    name: str
    created_at: str
    image_filename: str
    embedding: np.ndarray

    def to_public_dict(self) -> dict[str, str]:
        """Return JSON-serializable metadata without raw embedding bytes."""
        return {
            "id": self.person_id,
            "name": self.name,
            "created_at": self.created_at,
            "thumbnail_url": f"/api/people/{self.person_id}/photo",
        }


def _resize_if_oversized(image_bgr: np.ndarray, max_side: int = _MAX_ENROLL_SIDE) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    largest = max(height, width)
    if largest <= max_side:
        return image_bgr
    scale = max_side / largest
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


class SFaceRecognizer:
    """Detects faces with YuNet and matches them against enrolled SFace embeddings."""

    name = "yunet+sface"

    def __init__(
        self,
        *,
        models_dir: Path = Path("models"),
        gallery_dir: Path = Path("known_faces"),
        min_confidence: float = 0.6,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        auto_download: bool = True,
        yunet_path: Path | None = None,
        sface_path: Path | None = None,
    ) -> None:
        resolved_yunet = resolve_model_path(
            "yunet",
            models_dir=models_dir,
            explicit_path=yunet_path,
            auto_download=auto_download,
        )
        resolved_sface = resolve_model_path(
            "sface",
            models_dir=models_dir,
            explicit_path=sface_path,
            auto_download=auto_download,
        )

        self._lock = threading.Lock()
        self._input_size = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            model=str(resolved_yunet),
            config="",
            input_size=self._input_size,
            score_threshold=min_confidence,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(resolved_sface), "")
        self._gallery_dir = gallery_dir
        self._match_threshold = float(match_threshold)
        self._people: list[EnrolledPerson] = []
        self._load_gallery()

    @property
    def match_threshold(self) -> float:
        return self._match_threshold

    @match_threshold.setter
    def match_threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("match_threshold must be between 0.0 and 1.0")
        self._match_threshold = float(value)

    def _index_path(self) -> Path:
        return self._gallery_dir / "gallery.json"

    def _load_gallery(self) -> None:
        index_path = self._index_path()
        if not index_path.is_file():
            self._people = []
            return

        raw_items = json.loads(index_path.read_text(encoding="utf-8"))
        loaded: list[EnrolledPerson] = []
        for item in raw_items:
            emb_file = self._gallery_dir / item["embedding_filename"]
            if not emb_file.is_file():
                continue
            embedding = np.load(emb_file)
            loaded.append(
                EnrolledPerson(
                    person_id=item["id"],
                    name=item["name"],
                    created_at=item["created_at"],
                    image_filename=item["image_filename"],
                    embedding=embedding,
                )
            )
        self._people = loaded

    def _save_index(self) -> None:
        self._gallery_dir.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "id": person.person_id,
                "name": person.name,
                "created_at": person.created_at,
                "image_filename": person.image_filename,
                "embedding_filename": f"{person.person_id}.npy",
            }
            for person in self._people
        ]
        self._index_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_people(self) -> list[EnrolledPerson]:
        with self._lock:
            return list(self._people)

    def get_photo_path(self, person_id: str) -> Path | None:
        with self._lock:
            for person in self._people:
                if person.person_id == person_id:
                    path = self._gallery_dir / person.image_filename
                    return path if path.is_file() else None
        return None

    def _detect_raw_locked(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        height, width = frame_bgr.shape[:2]
        if (width, height) != self._input_size:
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)
        _, raw_faces = self._detector.detect(frame_bgr)
        return raw_faces

    def enroll_image(
        self,
        name: str,
        image_bgr: np.ndarray,
        *,
        spoof_detector: SpoofDetector | None = None,
        block_spoof: bool = True,
    ) -> EnrolledPerson:
        """Detect the primary face in image_bgr, optionally check spoof, and save."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name must not be empty.")
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Uploaded image could not be decoded.")

        prepared = _resize_if_oversized(image_bgr)
        with self._lock:
            raw_faces = self._detect_raw_locked(prepared)
            if raw_faces is None or len(raw_faces) == 0:
                raise ValueError("No face detected in the uploaded picture. Try a clearer front-facing photo.")

            # Pick the largest face bounding box in case background faces appear.
            primary_face = max(raw_faces, key=lambda row: float(row[2] * row[3]))
            x, y, w, h = (max(0, int(round(v))) for v in primary_face[:4])

            if spoof_detector is not None and block_spoof:
                pred = spoof_detector.predict_face(prepared, (x, y, w, h))
                if pred.is_spoof:
                    raise SpoofDetectedError(
                        (
                            f"Spoof detected in uploaded photo (score={pred.spoof_score:.2f}). "
                            "Upload a real photo or uncheck 'Block spoofed photos'."
                        ),
                        prediction=pred,
                    )

            aligned = self._recognizer.alignCrop(prepared, primary_face)
            embedding = self._recognizer.feature(aligned).copy()

            person_id = uuid.uuid4().hex[:10]
            image_filename = f"{person_id}.jpg"
            emb_filename = f"{person_id}.npy"
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

            self._gallery_dir.mkdir(parents=True, exist_ok=True)
            pad_x = int(w * 0.25)
            pad_y = int(h * 0.25)
            img_h, img_w = prepared.shape[:2]
            crop = prepared[
                max(0, y - pad_y) : min(img_h, y + h + pad_y),
                max(0, x - pad_x) : min(img_w, x + w + pad_x),
            ]
            thumbnail = crop if crop.size > 0 else prepared
            cv2.imwrite(str(self._gallery_dir / image_filename), thumbnail)
            np.save(self._gallery_dir / emb_filename, embedding)

            person = EnrolledPerson(
                person_id=person_id,
                name=clean_name,
                created_at=created_at,
                image_filename=image_filename,
                embedding=embedding,
            )
            self._people.append(person)
            self._save_index()
            return person

    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            remaining: list[EnrolledPerson] = []
            removed: EnrolledPerson | None = None
            for person in self._people:
                if person.person_id == person_id and removed is None:
                    removed = person
                else:
                    remaining.append(person)

            if removed is None:
                return False

            self._people = remaining
            self._save_index()
            (self._gallery_dir / removed.image_filename).unlink(missing_ok=True)
            (self._gallery_dir / f"{removed.person_id}.npy").unlink(missing_ok=True)
            return True

    def detect_and_recognize(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect faces in frame_bgr and match them against all enrolled people."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        with self._lock:
            raw_faces = self._detect_raw_locked(frame_bgr)
            if raw_faces is None or len(raw_faces) == 0:
                return []

            people_snapshot = list(self._people)
            threshold = self._match_threshold
            results: list[Detection] = []

            for row in raw_faces:
                x, y, w, h = (int(round(v)) for v in row[:4])
                keypoints = {
                    "right_eye": (int(round(row[4])), int(round(row[5]))),
                    "left_eye": (int(round(row[6])), int(round(row[7]))),
                    "nose_tip": (int(round(row[8])), int(round(row[9]))),
                    "right_mouth": (int(round(row[10])), int(round(row[11]))),
                    "left_mouth": (int(round(row[12])), int(round(row[13]))),
                }
                det_conf = float(row[14])

                label: str | None = None
                best_score: float | None = None
                if people_snapshot:
                    aligned = self._recognizer.alignCrop(frame_bgr, row)
                    feat = self._recognizer.feature(aligned)
                    top_score = -1.0
                    top_name = "Unknown"
                    for person in people_snapshot:
                        score = float(
                            self._recognizer.match(
                                feat, person.embedding, cv2.FaceRecognizerSF_FR_COSINE
                            )
                        )
                        if score > top_score:
                            top_score = score
                            top_name = person.name

                    best_score = top_score
                    label = top_name if top_score >= threshold else "Unknown"

                det = Detection(
                    bbox=(x, y, w, h),
                    confidence=det_conf,
                    keypoints=keypoints,
                    label=label,
                    match_score=best_score,
                )
                results.append(det.clamped(width, height))

            return results

    def close(self) -> None:
        return None
