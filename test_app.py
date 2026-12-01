import io
import json
import re
from datetime import timedelta

import pytest

import app as parking_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(parking_app, "DATABASE", tmp_path / "test.sqlite3")
    parking_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
    parking_app.init_db()
    return parking_app.app.test_client()


def register(client, email):
    page = client.get("/register")
    token = re.search(rb'name="csrf_token" value="([^"]+)"', page.data).group(1).decode()
    return client.post(
        "/register",
        data={"email": email, "password": "secure-pass-123", "csrf_token": token},
        follow_redirects=True,
    )


def csrf_from_dashboard(client):
    page = client.get("/")
    return re.search(rb'<meta name="csrf-token" content="([^"]+)"', page.data).group(1).decode()


def test_registration_login_and_place_search(client):
    response = register(client, "driver@example.com")
    assert response.status_code == 200
    assert b"Find your spot." in response.data

    lots = client.get("/api/lots?q=Demo")
    assert lots.status_code == 200
    result = lots.get_json()
    assert len(result) == 1
    assert result[0]["name"] == "Prototype Parking Lot"
    assert result[0]["total"] == 42


def test_reservations_are_user_scoped_and_expire(client):
    register(client, "first@example.com")
    csrf = csrf_from_dashboard(client)
    response = client.post(
        "/api/lots/1/reserve",
        json={"slot": "A1"},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 200

    slot = next(slot for slot in client.get("/api/lots/1").get_json()["slots"]
                if slot["name"] == "A1")
    assert slot["status"] == "reserved"
    assert slot["reserved_by_me"] is True

    second_client = parking_app.app.test_client()
    register(second_client, "second@example.com")
    second_csrf = csrf_from_dashboard(second_client)
    conflict = second_client.post(
        "/api/lots/1/reserve",
        json={"slot": "A1"},
        headers={"X-CSRF-Token": second_csrf},
    )
    assert conflict.status_code == 409
    with parking_app.get_db() as db:
        db.execute(
            "UPDATE reservations SET expires_at = ? WHERE lot_id = 1 AND slot_name = 'A1'",
            ((parking_app.utc_now() - timedelta(minutes=1)).isoformat(),),
        )
    refreshed = client.get("/api/lots/1").get_json()
    slot = next(slot for slot in refreshed["slots"] if slot["name"] == "A1")
    assert slot["status"] == "free"


def test_create_lot_requires_a_valid_calibrated_map(client):
    register(client, "manager@example.com")
    csrf = csrf_from_dashboard(client)
    slot_map = {
        "reference_size": [864, 496],
        "slots": {"P1": [[10, 10], [50, 10], [50, 40], [10, 40]]},
    }
    response = client.post(
        "/api/lots",
        data={
            "name": "North Garage",
            "place": "Central District",
            "address": "1 Main Street",
            "slot_map": (io.BytesIO(json.dumps(slot_map).encode()), "map.json"),
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 201
    assert response.get_json()["total"] == 1

    bad_map = {"reference_size": [1920, 1080], "slots": {"P2": []}}
    invalid = client.post(
        "/api/lots",
        data={
            "name": "Bad Lot",
            "place": "Central District",
            "slot_map": (io.BytesIO(json.dumps(bad_map).encode()), "bad.json"),
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert invalid.status_code == 400
    assert "reference_size" in invalid.get_json()["error"]

    non_object_map = client.post(
        "/api/lots",
        data={
            "name": "Bad JSON Shape",
            "place": "Central District",
            "slot_map": (io.BytesIO(b"[]"), "bad.json"),
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert non_object_map.status_code == 400


def test_video_upload_rejects_non_video_extensions(client):
    register(client, "uploader@example.com")
    csrf = csrf_from_dashboard(client)
    response = client.post(
        "/api/lots/1/videos",
        data={"video": (io.BytesIO(b"not a video"), "notes.txt")},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 400
    assert "MP4" in response.get_json()["error"]
