"""Tests for FastAPI Web UI endpoints and LiveRecognitionSession."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from face_req.antispoof import SpoofPrediction
from face_req.config import AppConfig
from face_req.detectors.base import Detection
from face_req.recognizer import EnrolledPerson, SpoofDetectedError
from face_req.web.server import LiveRecognitionSession, create_app


class _FakeSource:
    def __init__(self) -> None:
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        return True, np.zeros((120, 160, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class _FakeRecognizer:
    name = "fake-sface"

    def __init__(self, gallery_dir: Path) -> None:
        self.gallery_dir = gallery_dir
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.match_threshold = 0.363
        self._people: list[EnrolledPerson] = []

    def list_people(self) -> list[EnrolledPerson]:
        return list(self._people)

    def get_photo_path(self, person_id: str) -> Path | None:
        for person in self._people:
            if person.person_id == person_id:
                path = self.gallery_dir / person.image_filename
                return path if path.is_file() else None
        return None

    def enroll_image(
        self,
        name: str,
        image_bgr: np.ndarray,
        *,
        spoof_detector=None,  # type: ignore[no-untyped-def]
        block_spoof: bool = True,
    ) -> EnrolledPerson:
        if not name.strip():
            raise ValueError("Person name must not be empty.")
        # Treat an all-black image as "no face detected" in this fake.
        if int(image_bgr.sum()) == 0:
            raise ValueError("No face detected in the uploaded picture.")

        if spoof_detector is not None and block_spoof:
            pred = spoof_detector.predict_face(image_bgr, (10, 10, 40, 40))
            if pred.is_spoof:
                raise SpoofDetectedError("Spoof detected in uploaded photo.", pred)

        pid = f"p{len(self._people) + 1}"
        img_name = f"{pid}.jpg"
        cv2.imwrite(str(self.gallery_dir / img_name), image_bgr)
        person = EnrolledPerson(
            person_id=pid,
            name=name.strip(),
            created_at="2026-11-30T00:00:00+00:00",
            image_filename=img_name,
            embedding=np.ones((1, 128), dtype=np.float32),
        )
        self._people.append(person)
        return person

    def delete_person(self, person_id: str) -> bool:
        for idx, person in enumerate(self._people):
            if person.person_id == person_id:
                self._people.pop(idx)
                return True
        return False

    def detect_and_recognize(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self._people:
            return [Detection(bbox=(20, 20, 40, 40), confidence=0.92)]
        return [
            Detection(
                bbox=(20, 20, 40, 40),
                confidence=0.95,
                label=self._people[0].name,
                match_score=0.71,
            )
        ]


def _encode_png(value: int) -> bytes:
    img = np.full((64, 64, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _FakeSpoofDetector:
    def __init__(self, *, threshold: float = 0.5, force_live_spoof: bool = False) -> None:
        self.spoof_threshold = threshold
        self.invert_labels = False
        self.force_live_spoof = force_live_spoof

    def predict_face(
        self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int], margin: float = 0.2
    ) -> SpoofPrediction:
        # Treat pixel intensity < 120 as spoof in tests.
        is_spoof = int(frame_bgr[0, 0, 0]) < 120
        score = 0.91 if is_spoof else 0.08
        return SpoofPrediction(is_spoof=is_spoof, spoof_score=score)

    def annotate_detections(
        self, frame_bgr: np.ndarray, detections: list[Detection]
    ) -> list[Detection]:
        if self.force_live_spoof:
            return [replace(d, is_spoof=True, spoof_score=0.92) for d in detections]
        return [replace(d, is_spoof=False, spoof_score=0.07) for d in detections]


def test_web_api_enrollment_settings_and_camera_lifecycle(tmp_path: Path) -> None:
    cfg = AppConfig(
        web=True,
        gallery_dir=tmp_path / "gallery",
        snapshots_dir=tmp_path / "snapshots",
        spoof_check=False,
    )
    fake_rec = _FakeRecognizer(cfg.gallery_dir)
    fake_source = _FakeSource()
    session = LiveRecognitionSession(
        cfg,
        recognizer=fake_rec,  # type: ignore[arg-type]
        spoof_detector=_FakeSpoofDetector(),
        source_factory=lambda _cfg: fake_source,
    )
    session.spoof_enabled = True
    app = create_app(cfg, session=session)

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        home = client.get("/")
        assert home.status_code == 200
        assert "Live Facial Detection" in home.text

        # Empty/corrupt upload rejected.
        bad_img = client.post(
            "/api/people",
            data={"name": "Alice"},
            files={"file": ("bad.png", b"not-an-image", "image/png")},
        )
        assert bad_img.status_code == 400

        # No-face upload rejected.
        no_face = client.post(
            "/api/people",
            data={"name": "Alice"},
            files={"file": ("blank.png", _encode_png(0), "image/png")},
        )
        assert no_face.status_code == 400
        assert "No face detected" in no_face.json()["detail"]

        # Valid upload enrolls Alice.
        created = client.post(
            "/api/people",
            data={"name": "Alice"},
            files={"file": ("alice.png", _encode_png(200), "image/png")},
        )
        assert created.status_code == 201
        person = created.json()
        assert person["name"] == "Alice"

        people = client.get("/api/people").json()
        assert len(people) == 1
        photo_resp = client.get(person["thumbnail_url"])
        assert photo_resp.status_code == 200

        # Start camera, verify matched person appears in status, save snapshot, stop camera.
        start_resp = client.post("/api/camera/start")
        assert start_resp.status_code == 200
        assert start_resp.json()["camera_running"] is True

        matched: list[str] = []
        for _ in range(25):
            status_json = client.get("/api/status").json()
            matched = status_json["matched_names"]
            if matched:
                break
            time.sleep(0.02)
        assert matched == ["Alice"]

        snap_resp = client.post("/api/snapshot")
        assert snap_resp.status_code == 200
        assert Path(snap_resp.json()["path"]).is_file()

        settings_resp = client.post(
            "/api/settings", json={"blur_faces": True, "match_threshold": 0.45}
        )
        assert settings_resp.status_code == 200
        assert settings_resp.json()["blur_faces"] is True
        assert settings_resp.json()["match_threshold"] == 0.45

        stop_resp = client.post("/api/camera/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["camera_running"] is False
        assert fake_source.released is True

        # Delete person.
        assert client.delete(f"/api/people/{person['id']}").status_code == 200
        assert client.delete(f"/api/people/{person['id']}").status_code == 404


def test_web_api_blocks_spoofed_upload_and_flags_live_spoof(tmp_path: Path) -> None:
    cfg = AppConfig(
        web=True,
        gallery_dir=tmp_path / "gallery",
        snapshots_dir=tmp_path / "snapshots",
        block_spoof_uploads=True,
    )
    fake_rec = _FakeRecognizer(cfg.gallery_dir)
    fake_source = _FakeSource()
    spoof = _FakeSpoofDetector(force_live_spoof=True)
    session = LiveRecognitionSession(
        cfg,
        recognizer=fake_rec,  # type: ignore[arg-type]
        spoof_detector=spoof,
        source_factory=lambda _cfg: fake_source,
    )
    app = create_app(cfg, session=session)

    with TestClient(app) as client:
        # Intensity 80 triggers _FakeSpoofDetector -> blocked with 400.
        blocked = client.post(
            "/api/people",
            data={"name": "Bob"},
            files={"file": ("spoof.png", _encode_png(80), "image/png")},
        )
        assert blocked.status_code == 400
        assert "Spoof detected" in blocked.json()["detail"]

        # Explicitly allowing spoof bypasses upload block when user chooses.
        allowed = client.post(
            "/api/people",
            data={"name": "Bob", "allow_spoof": "true"},
            files={"file": ("spoof.png", _encode_png(80), "image/png")},
        )
        assert allowed.status_code == 201

        client.post("/api/camera/start")
        status_json = {}
        for _ in range(25):
            status_json = client.get("/api/status").json()
            if status_json["spoof_detected"]:
                break
            time.sleep(0.02)

        assert status_json["spoof_detected"] is True
        assert status_json["spoof_count"] == 1
        # Spoofed face must NOT be reported as a verified match.
        assert status_json["matched_names"] == []

        updated = client.post(
            "/api/settings",
            json={"spoof_enabled": False, "spoof_threshold": 0.65, "invert_spoof_labels": True},
        ).json()
        assert updated["spoof_enabled"] is False
        assert updated["spoof_threshold"] == 0.65
        assert updated["invert_spoof_labels"] is True
        client.post("/api/camera/stop")
