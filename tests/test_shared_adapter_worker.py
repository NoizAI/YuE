from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from yue2.pipeline import YuE2Pipeline
from yue2.protocol import CODEC_OFFSET, GenerationConfig
from yue2.service import Settings, create_app


@pytest.mark.parametrize(("score_options", "sampling", "expected_budget"), [
    ({"cot": "off"}, None, 9000),
    ({"cot": "full", "abc": "X:1\nK:C\nCDEF"}, None, 9000),
    ({"cot": "melody", "abc": "X:1\nK:C\nCDEF"}, {"max_tokens": 10_000}, 10_000),
], ids=["create-default", "remix-default", "explicit-override"])
def test_semantic_generation_uses_configured_default_or_explicit_budget(score_options, sampling, expected_budget):
    pipe = object.__new__(YuE2Pipeline)
    pipe.tokenizer = SimpleNamespace(encode=lambda text: [1])
    pipe.generation_config = GenerationConfig()
    pipe.progress = False
    pipe._generate = Mock(return_value=([CODEC_OFFSET], {}, False))
    plan = pipe.plan(style="Pop", lyrics="Sample", **score_options)

    pipe.generate_semantic(plan, sampling=sampling)

    assert pipe._generate.call_args.args[1].max_tokens == expected_budget


def test_ordinary_and_kto_share_one_queue_and_claim_separate_waves(tmp_path):
    settings = Settings(
        api_key="worker-test-only-key", data_dir=tmp_path, kto_adapter_path=tmp_path / "adapter",
        max_pending=4,
    )
    app = create_app(settings=settings)
    worker = app.state.worker
    worker.ready = True
    worker.pipeline = SimpleNamespace(ready_adapters=("kto",))
    client = TestClient(app, headers={"Authorization": f"Bearer {settings.api_key}"})

    ordinary = {"n": 2, "style": "Pop", "lyrics": "[Verse]\nSample", "cot": "off"}
    instrumental = {
        "n": 2, "style": "Piano", "lyrics": "[Instrumental]", "cot": "melody",
        "adapter": "kto", "abc": "X:1\nK:C\nCDEF",
    }
    plan = {**instrumental, "stage": "plan"}
    assert client.post("/v1/jobs", json=plan).status_code == 422
    assert client.get("/internal/load").json()["adapters"] == ["kto"]
    assert client.post("/v1/jobs", json=instrumental).status_code == 202
    assert client.post("/v1/jobs", json=ordinary).status_code == 202
    assert client.post("/v1/jobs", json=ordinary).status_code == 429
    assert client.get("/internal/load").json()["queue_depth"] == 4

    first = worker._claim_next()
    second = worker._claim_next()
    assert [request.get("adapter") for _, request in first] == ["kto", "kto"]
    assert [request.get("adapter") for _, request in second] == [None, None]


def test_adapter_readiness_does_not_block_base_jobs(tmp_path):
    settings = Settings(api_key="worker-test-only-key", data_dir=tmp_path, kto_adapter_path=tmp_path)
    app = create_app(settings=settings)
    worker = app.state.worker
    client = TestClient(app, headers={"Authorization": f"Bearer {settings.api_key}"})
    instrumental = {
        "style": "Piano", "lyrics": "[Instrumental]", "cot": "melody",
        "adapter": "kto", "abc": "X:1\nK:C\nCDEF",
    }

    assert client.get("/internal/load").json()["adapters"] == []
    worker.ready = True
    worker.pipeline = SimpleNamespace(ready_adapters=())
    assert client.post("/v1/jobs", json=instrumental).status_code == 503
    assert client.post("/v1/jobs", json={"style": "Pop", "lyrics": "Sample"}).status_code == 202
    worker.pipeline.ready_adapters = ("kto",)
    (tmp_path / "draining").touch()
    assert client.get("/internal/load").json()["adapters"] == []
    assert client.post("/v1/jobs", json=instrumental).status_code == 503


def test_hum_accepts_one_idempotent_job_without_affecting_other_modes(tmp_path):
    settings = Settings(api_key="worker-test-only-key", data_dir=tmp_path, max_pending=2)
    app = create_app(settings=settings)
    worker = app.state.worker
    worker.ready = True
    client = TestClient(app, headers={"Authorization": f"Bearer {settings.api_key}"})
    hum = dict(mode="hum_to_song", theme_abc="V: Vocal\nC4D4", cot="melody", style="Pop", lyrics="Sample")

    assert client.post("/v1/jobs", json=hum).status_code == 422
    worker.hum_renderer = object()
    assert client.get("/internal/load").json()["features"] == ["hum_to_song"]
    assert client.post("/v1/jobs", json={**hum, "n": 2}).status_code == 422

    header = {"Idempotency-Key": "hum-a"}
    first = client.post("/v1/jobs", json=hum, headers=header)
    retry = client.post("/v1/jobs", json=hum, headers=header)
    normal = client.post("/v1/jobs", json={"style": "Pop", "lyrics": "Sample"})
    assert (first.status_code, retry.status_code, normal.status_code) == (202, 200, 202)
    assert first.json()["id"] == retry.json()["id"]
    assert client.get("/internal/load").json()["queue_depth"] == 2


@pytest.mark.parametrize("score_options", [
    {"cot": "off", "abc": None},
    {"cot": "full", "abc": "X:1\nK:C\nCDEF"},
], ids=["create", "remix"])
def test_existing_job_is_still_idempotent_after_enabling_hum(tmp_path, score_options):
    settings = Settings(api_key="worker-test-only-key", data_dir=tmp_path)
    app = create_app(settings=settings)
    worker = app.state.worker
    worker.ready = True
    worker.hum_renderer = object()
    payload = {"style": "Pop", "lyrics": "Sample", "seed": 42, **score_options}
    existing, _ = worker.store.submit({**payload, "cfg_scale": None}, settings.max_pending, "prior-job")
    client = TestClient(app, headers={"Authorization": f"Bearer {settings.api_key}"})

    response = client.post("/v1/jobs", json=payload, headers={"Idempotency-Key": "prior-job"})

    assert response.status_code == 200
    assert response.json()["id"] == existing["id"]
    assert worker.store.load_snapshot()["queue_depth"] == 1
