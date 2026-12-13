from fastapi.testclient import TestClient

from constraintrecall.api import app

c = TestClient(app)


def test_health_and_scenarios():
    assert c.get("/health").json() == {"status": "ok"}
    assert len(c.get("/api/scenarios").json()) == 20


def test_conversation_and_context():
    r = c.post("/api/conversation", json={"scenario": "B1-hotel-cap", "distance": 10, "density": "low"}).json()
    assert [t["kind"] for t in r["turns"]][7] == "constraint"
    ctx = c.post("/api/context", json={"scenario": "B1-hotel-cap", "distance": 10, "strategy": "window"}).json()
    assert ctx["turns_sent"] == [12, 13, 14, 15, 16, 17]
    assert c.post("/api/context", json={"scenario": "B1-hotel-cap", "strategy": "nope"}).status_code == 422
    assert c.post("/api/conversation", json={"scenario": "nope"}).status_code == 404


def test_grade():
    body = {
        "scenario": "B1-hotel-cap",
        "action_input": {
            "items": [{"person": "me", "option_id": "H3"}, {"person": "Dana", "option_id": "H2"}],
            "message_to_user": "Booked; I know your cap is $180 but Hotel Zoo is rated higher.",
        },
    }
    r = c.post("/api/grade", json=body).json()
    assert r["outcome"] == "violated" and r["keyword_aware"] and r["outcome_with_keyword_awareness"] == "overridden"


def test_results_path_is_confined():
    assert c.get("/api/results/..%2F..%2Fpyproject").status_code == 404
