"""Tests for FastAPI Web UI endpoints and LiveRecognitionSession."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from face_req.config import AppConfig
from face_req.detectors.base import Detection
from face_req.recognizer import EnrolledPerson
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

    def enroll_image(self, name: str, image_bgr: np.ndarray) -> EnrolledPerson:
        if not name.strip():
            raise ValueError("Person name must not be empty.")
        # Treat an all-black image as "no face detected" in this fake.
        if int(image_bgr.sum()) == 0:
            raise ValueError("No face detected in the uploaded picture.")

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


def test_web_api_enrollment_settings_and_camera_lifecycle(tmp_path: Path) -> None:
    cfg = AppConfig(
        web=True,
        gallery_dir=tmp_path / "gallery",
        snapshots_dir=tmp_path / "snapshots",
    )
    fake_rec = _FakeRecognizer(cfg.gallery_dir)
    fake_source = _FakeSource()
    session = LiveRecognitionSession(
        cfg,
        recognizer=fake_rec,  # type: ignore[arg-type]
        source_factory=lambda _cfg: fake_source,
    )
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
