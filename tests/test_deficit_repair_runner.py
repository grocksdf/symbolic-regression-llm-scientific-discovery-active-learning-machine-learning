"""Metadata and response-order checks; no live provider or benchmark data."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_deficit_structural_repair as runner
from scripts import deficit_structural_repair as loop


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "source_identity", lambda p: {"root": str(p), "hash": "fixture"})
    monkeypatch.setattr(runner, "runtime_identity", lambda: {"runtime": "fixture"})
    env = tmp_path / "provider.env"
    env.write_text("OPENAI_API_KEY=unused-fixture", encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"schema": "response-free-provider-transport-preflight-v2",
        "http_status": 200, "classification": "transport_2xx", "openai_completion_contract_valid": True,
        "scientific_data_accessed": False, "base_url": "https://example.invalid/v1",
        "model": "fixture", "provider_env_path": str(env), "reasoning_effort": "low", "thinking_type": ""}))
    counter = 0

    def role(name):
        nonlocal counter
        counter += 1
        path = tmp_path / (name + ".npz")
        x = np.arange(20., dtype=float)[:, None] + 100 * counter
        np.savez(path, X=x, y=x[:, 0] + np.sin(x[:, 0]))
        return {"path": str(path), "row_ids": [f"{name}:{i}" for i in range(len(x))]}

    data = {"fit": role("fit"), "reporting": role("report")}
    data.update({r: [role(f"{r}{cycle}") for cycle in range(2)] for r in runner.CYCLE_ROLES})
    value = {"development_only": True, "E0": [{"expression": "x0", "source": "fixture-engine"}],
        "config": {}, "data": data,
        "provider": {"provider_env": str(env), "provider_gate": str(gate),
            "provider_url": "https://example.invalid/v1", "provider_model": "fixture",
            "reasoning_effort": "low", "max_tokens": 1000, "max_total_input_bytes": 65536}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path, value


def test_prepare_never_opens_arrays_or_provider_and_binds_every_input(manifest, tmp_path, monkeypatch):
    path, _ = manifest
    monkeypatch.setattr(runner.np, "load", lambda *a, **k: pytest.fail("array opened at prepare"))
    monkeypatch.setattr(runner, "_make_runtime", lambda *a: pytest.fail("provider runtime at prepare"))
    freeze = runner.prepare(path, tmp_path / "freeze.json")
    runner.verify(freeze)
    assert freeze["predictive_backend"] == runner.REFERENCE_BACKEND
    assert len(freeze["data"]["diagnosis"]) == 2
    assert not freeze["provider"]["provider_gate_credential_content_bound"]
    assert not freeze["confirmation_access_authorized"]
    assert freeze["identity"]
    with pytest.raises(FileExistsError):
        runner.prepare(path, tmp_path / "freeze.json")


@pytest.mark.parametrize("change", ["role_overlap", "confirmation", "provider", "config"])
def test_prepare_rejects_crossed_contracts(manifest, tmp_path, change):
    path, value = manifest
    if change == "role_overlap":
        value["data"]["admission"][1]["row_ids"] = value["data"]["diagnosis"][0]["row_ids"]
    elif change == "confirmation":
        value["development_only"] = False
    elif change == "provider":
        value["provider"]["provider_model"] = "unprobed-model"
    else:
        value["config"]["selection_slots"] = 100
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        runner.prepare(path, tmp_path / "freeze.json")


def test_source_or_input_change_blocks_before_any_execution(manifest, tmp_path, monkeypatch):
    path, value = manifest
    freeze_path = tmp_path / "freeze.json"
    f = runner.prepare(path, freeze_path)
    monkeypatch.setattr(runner, "source_identity", lambda p: {"changed": True})
    with pytest.raises(ValueError, match="source"):
        runner.verify(f)
    monkeypatch.setattr(runner, "source_identity", lambda p: {"root": str(p), "hash": "fixture"})
    Path(value["data"]["reporting"]["path"]).write_bytes(b"mutated")
    with pytest.raises(ValueError, match="input changed"):
        runner.execute(freeze_path, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_execution_reads_roles_lazily_and_report_only_after_frozen_bank(manifest, tmp_path, monkeypatch):
    path, _ = manifest
    freeze_path = tmp_path / "freeze.json"
    runner.prepare(path, freeze_path)
    opened = []
    original = runner._load_role

    def record(entry, role):
        opened.append(entry["row_ids"][0])
        return original(entry, role)

    monkeypatch.setattr(runner, "_load_role", record)
    monkeypatch.setattr(runner, "_make_runtime", lambda *args: SimpleNamespace(fixture=True))

    def fake_loop(**kwargs):
        assert opened == ["fit:0"]
        assert kwargs["runtime"].fixture
        with pytest.raises(ValueError, match="reporting requires"):
            kwargs["read_reporting"]()
        for cycle in range(2):
            for role in runner.CYCLE_ROLES:
                ids, data = kwargs["read_cycle"](cycle, role)
                assert tuple(kwargs["row_ids"][role][cycle]) == ids
                assert len(data.X) == 20
        with pytest.raises(ValueError, match="repeated"):
            kwargs["read_cycle"](0, "diagnosis")
        with pytest.raises(ValueError, match="reporting requires"):
            kwargs["read_reporting"]()
        out = kwargs["output_root"]
        out.mkdir()
        (out / "FINAL_BANK_FROZEN.json").write_text("{}")
        kwargs["read_reporting"]()
        with pytest.raises(ValueError):
            kwargs["read_reporting"]()
        assert opened[-1] == "report:0"
        return {"protocol_complete": True, "fixture_only": True}

    monkeypatch.setattr(loop, "run_repair_loop", fake_loop)
    result = runner.execute(freeze_path, tmp_path / "run")
    assert result["protocol_complete"]
    assert (tmp_path / "run" / "FREEZE.json").read_bytes() == freeze_path.read_bytes()
    with pytest.raises(FileExistsError):
        runner.execute(freeze_path, tmp_path / "run")


def test_terminal_failure_keeps_artifacts_without_provider_secret(manifest, tmp_path, monkeypatch):
    path, _ = manifest
    freeze_path = tmp_path / "freeze.json"
    runner.prepare(path, freeze_path)
    monkeypatch.setattr(runner, "_make_runtime", lambda *args: SimpleNamespace())

    def fail(**kwargs):
        kwargs["output_root"].mkdir()
        (kwargs["output_root"] / "prior_evidence.txt").write_text("preserved")
        raise RuntimeError("secret-must-not-enter-wrapper-artifact")

    monkeypatch.setattr(loop, "run_repair_loop", fail)
    with pytest.raises(RuntimeError):
        runner.execute(freeze_path, tmp_path / "run")
    failure = (tmp_path / "run" / "FAILURE.json").read_text()
    assert "secret-must-not" not in failure
    assert json.loads(failure)["artifacts_preserved"]
    assert (tmp_path / "run" / "loop" / "prior_evidence.txt").read_text() == "preserved"
