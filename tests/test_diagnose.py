"""Phase 3: the diagnosis input, labels, rules, teacher plumbing, spend cap and serving."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest

from gpuops.diagnose import batch, dataset, deepseek, evals, teacher
from gpuops.diagnose.ollama import DiagnoserError, OllamaDiagnoser
from gpuops.diagnose.rules import RuleDiagnoser
from gpuops.diagnose.schema import ACTION_FOR, FAILURE_CLASSES, Diagnosis, diagnosis_json_schema
from gpuops.diagnose.targets import grounded, template
from gpuops.diagnose.window import build_input, render

from .diag_fixtures import CONFIG, EXPECTED, ONSET, history


def make_input(kind: str | None, **kw):
    h = history(kind)
    status = "succeeded" if h["exit_code"] == 0 else "failed"
    return build_input(
        run_id="r1",
        status=kw.pop("status", status),
        exit_code=kw.pop("exit_code", h["exit_code"]),
        config=CONFIG,
        metrics=h["metrics"],
        logs=kw.pop("logs", h["logs"]),
        **kw,
    )


# -- schema --------------------------------------------------------------------------


def test_every_class_has_one_action():
    assert set(ACTION_FOR) == set(FAILURE_CLASSES)
    assert len(set(ACTION_FOR.values())) == len(FAILURE_CLASSES)


def test_json_schema_is_closed_and_lists_every_class():
    schema = diagnosis_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["failure_class"]["enum"]) == set(FAILURE_CLASSES)
    assert set(schema["required"]) == set(schema["properties"])


def test_diagnosis_rejects_out_of_range_and_empty_evidence():
    good = template(make_input("nan"), "nan_loss", ONSET).model_dump()
    with pytest.raises(ValueError):
        Diagnosis.model_validate({**good, "confidence": 1.5})
    with pytest.raises(ValueError):
        Diagnosis.model_validate({**good, "evidence": ["  "]})
    assert len(Diagnosis.model_validate({**good, "evidence": ["a 1", "b 2", "c 3", "d 4", "e 5"]}).evidence) == 4


# -- the window the model reads ------------------------------------------------------


def test_render_is_deterministic_and_compact():
    a, b = render(make_input("lr_spike")), render(make_input("lr_spike"))
    assert a == b
    assert len(a) < 3000  # roughly 1k tokens, well inside a 4k context


def test_log_tail_drops_step_lines_and_machine_paths():
    inp = make_input("preemption")
    assert not any(line.startswith("step ") for line in inp.log_tail)
    assert any("ckpt-0000050.pt" in line for line in inp.log_tail)
    assert not any("scratch-123" in line for line in inp.log_tail)


def test_cut_hides_the_future():
    inp = make_input("nan", until_step=ONSET - 5, status="running", exit_code=None)
    assert inp.observed_steps.endswith(str(ONSET - 5))
    assert "nan" not in render(inp).split("recent", 1)[-1]
    assert RuleDiagnoser().diagnose(inp).failure_class == "healthy"


# -- labels ---------------------------------------------------------------------------


def test_label_needs_the_fault_to_be_visible():
    fault = {"kind": "oom", "at_step": 60}
    assert not dataset._visible(None, 100, [])
    assert not dataset._visible(fault, 59, ["step 59 loss 1"])
    assert dataset._visible(fault, 60, [])
    # A crash shows in the logs before any metric at its step exists.
    assert dataset._visible(fault, 59, ["MemoryError: out of memory: tried to allocate 2.00 GiB at step 60"])


def test_windows_split_by_run_and_never_leak_the_fault():
    runs = []
    for i, kind in enumerate([None, "nan", "lr_spike", "oom"] * 5):
        h = history(kind)
        lines = [ln for ln in h["logs"]]
        runs.append(
            {
                "run_id": f"run-{i}",
                "config": CONFIG,
                "fault": {"kind": kind, "at_step": ONSET} if kind else None,
                "exit_code": h["exit_code"],
                "lines": lines,
            }
        )
    rows = list(dataset.build_windows(runs))
    by_run: dict[str, set[str]] = {}
    for r in rows:
        by_run.setdefault(r["run_id"], set()).add(r["split"])
        assert "fault" not in r["input"] and "at_step" not in json.dumps(r["input"])
        if r["label"]["failure_class"] == "healthy":
            assert r["label"]["onset_step"] is None
    assert all(len(splits) == 1 for splits in by_run.values())
    assert {s for splits in by_run.values() for s in splits} == {"train", "val", "test"}
    assert {r["label"]["failure_class"] for r in rows} == {"healthy", "nan_loss", "lr_spike", "oom"}


# -- rules and templates -----------------------------------------------------------------


@pytest.mark.parametrize("kind", list(EXPECTED))
def test_rules_name_each_class_with_grounded_evidence(kind):
    inp = make_input(kind)
    d = RuleDiagnoser().diagnose(inp)
    assert d.failure_class == EXPECTED[kind]
    assert d.action == ACTION_FOR[d.failure_class]
    if kind is None:
        assert d.onset_step is None
    else:
        assert d.onset_step == ONSET
    assert grounded(d.evidence, render(inp)), d.evidence


def test_rollback_advice_names_a_checkpoint_before_the_failure():
    d = RuleDiagnoser().diagnose(make_input("lr_spike"))
    assert "step 50" in d.recommended_action


def test_grounding_catches_made_up_numbers():
    rendered = render(make_input("nan"))
    assert grounded(["loss became nan at step 60"], rendered)
    assert not grounded(["loss reached 123.456 at step 9999"], rendered)


# -- Ollama ---------------------------------------------------------------------------


def _ollama(handler) -> OllamaDiagnoser:
    return OllamaDiagnoser("m", "http://ollama", transport=httpx.MockTransport(handler))


def test_ollama_answer_is_validated():
    answer = template(make_input("oom"), "oom", ONSET).model_dump_json()
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": answer}})

    d = _ollama(handler).diagnose(make_input("oom"))
    assert d.failure_class == "oom"
    assert "format" not in seen  # free text by default, see gpuops.diagnose.ollama
    assert seen["options"]["temperature"] == 0


def test_ollama_schema_is_opt_in():
    answer = template(make_input("oom"), "oom", ONSET).model_dump_json()
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": answer}})

    OllamaDiagnoser("m", "http://ollama", transport=httpx.MockTransport(handler), schema=True).diagnose(
        make_input("oom")
    )
    assert seen["format"] == diagnosis_json_schema()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, json={"message": {"content": "not json"}}),
        httpx.Response(200, json={"message": {"content": '{"failure_class": "gremlins"}'}}),
        httpx.Response(200, json={}),
    ],
)
def test_ollama_failures_raise_diagnoser_error(response):
    with pytest.raises(DiagnoserError):
        _ollama(lambda request: response).diagnose(make_input(None))


# -- the spend cap -------------------------------------------------------------------------


class FakeBatches:
    def __init__(self, output_tokens: int = 100) -> None:
        self.created: list[list[dict]] = []
        self.output_tokens = output_tokens

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"b{len(self.created)}")

    def retrieve(self, batch_id):
        return SimpleNamespace(processing_status="ended")

    def results(self, batch_id):
        reqs = self.created[int(batch_id[1:]) - 1]
        for r in reqs:
            msg = SimpleNamespace(
                usage={"input_tokens": 1000, "output_tokens": self.output_tokens},
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text='{"ok": true}')],
            )
            yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=msg))


def _items(n: int, model: str = "claude-opus-5-5") -> list[batch.Item]:
    params = {"model": model, "max_tokens": 1500, "system": "s", "messages": [{"role": "user", "content": "x" * 3000}]}
    return [batch.Item(f"w{i}", params) for i in range(n)]


def test_cap_is_never_passed_and_a_rerun_resumes(tmp_path: Path):
    items = _items(40)
    worst = batch.worst_case_usd(items[0])
    cap = worst * 8.5
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(output_tokens=1000)))
    runner = batch.CappedBatchRunner(
        client, tmp_path / "state.json", tmp_path / "raw.jsonl", max_usd=cap, chunk_size=10, log=lambda m: None
    )
    with pytest.raises(batch.CapReached):
        runner.run(items)
    assert runner.spent <= cap
    sent = runner.sent_ids()
    # Real answers cost less than the worst case, so later chunks still fit.
    assert 8 <= len(sent) < 40
    first_batches = len(client.messages.batches.created)

    again = batch.CappedBatchRunner(
        client, tmp_path / "state.json", tmp_path / "raw.jsonl", max_usd=cap * 10, chunk_size=10, log=lambda m: None
    )
    again.run(items)
    resent = [r["custom_id"] for b in client.messages.batches.created[first_batches:] for r in b]
    assert not set(resent) & sent
    assert again.sent_ids() == {i.custom_id for i in items}
    lines = (tmp_path / "raw.jsonl").read_text().splitlines()
    assert len(lines) == 40


def test_cost_maths():
    pin, pout = batch.price("claude-opus-5-5")
    assert math.isclose(pin * 1e6, 2.0) and math.isclose(pout * 1e6, 10.0)  # half of $4 / $20
    assert math.isclose(batch.usage_usd("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 0}), 2.0)
    with pytest.raises(ValueError, match="no price"):
        batch.price("claude-unknown")


# -- teacher ------------------------------------------------------------------------------


def _window_row(kind: str | None, wid: str = "run-1:final", split: str = "train") -> dict:
    inp = make_input(kind)
    cls = EXPECTED[kind]
    return {
        "id": wid,
        "run_id": wid.split(":")[0],
        "split": split,
        "label": {"failure_class": cls, "onset_step": None if cls == "healthy" else ONSET},
        "input": inp.model_dump(mode="json"),
    }


def test_teacher_request_shape():
    item = teacher.request_for(_window_row("nan"))
    assert item.custom_id == "run-1__final"
    params = item.params
    assert params["model"] == "claude-opus-5-5"
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in params and "temperature" not in params
    assert "nan_loss" in params["messages"][0]["content"]


def test_teacher_answers_are_checked(tmp_path: Path):
    rows = [_window_row("nan", "a:final"), _window_row("nan", "b:final"), _window_row("nan", "c:final")]
    dataset.write_jsonl(tmp_path / "windows.jsonl.gz", rows)
    good = {
        "evidence": ["loss became nan at step 60"],
        "root_cause": "The loss overflowed.",
        "recommended_action": "Roll back to step 50 and add gradient clipping.",
        "confidence": 0.9,
    }
    made_up = {**good, "evidence": ["loss hit 99999 at step 7"]}
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        "\n".join(
            json.dumps(a)
            for a in [
                {"custom_id": "a__final", "type": "succeeded", "stop_reason": "end_turn", "text": json.dumps(good)},
                {"custom_id": "b__final", "type": "succeeded", "stop_reason": "end_turn", "text": json.dumps(made_up)},
                {"custom_id": "c__final", "type": "succeeded", "stop_reason": "refusal", "text": ""},
            ]
        )
    )
    counts = teacher.collect(tmp_path, raw, tmp_path / "rationales.jsonl")
    assert counts == {"ok": 1, "rejected": 2, "missing": 0}
    out = {r["id"]: r for r in dataset.read_jsonl(tmp_path / "rationales.jsonl")}
    assert out["a:final"]["ok"] and not out["b:final"]["ok"] and out["c:final"]["reason"] == "refused"

    # The SFT target keeps the label's class and action; only the wording comes from the teacher.
    target, source = dataset.target_for(rows[0], out["a:final"]["rationale"])
    assert source == "teacher" and target.failure_class == "nan_loss" and target.action == ACTION_FOR["nan_loss"]


# -- deepseek teacher ---------------------------------------------------------------------

GOOD_RATIONALE = {
    "evidence": ["loss became nan at step 60"],
    "root_cause": "The loss overflowed.",
    "recommended_action": "Roll back to step 50 and add gradient clipping.",
    "confidence": 0.9,
}


def _ds_items(n: int, model: str = "deepseek-v4-pro") -> list:
    return [teacher.deepseek_request_for(_window_row("nan", f"w{i}:final"), model) for i in range(n)]


def _ds_client(handler) -> httpx.Client:
    return httpx.Client(base_url=deepseek.BASE_URL, transport=httpx.MockTransport(handler))


def _ds_answer(text: str, finish: str = "stop", completion: int = 400) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 900, "completion_tokens": completion},
        },
    )


def test_deepseek_request_shape():
    item = teacher.deepseek_request_for(_window_row("nan"))
    p = item.params
    assert item.custom_id == "run-1__final" and p["model"] == "deepseek-v4-pro"
    assert p["response_format"] == {"type": "json_object"} and p["thinking"] == {"type": "disabled"}
    assert p["messages"][0]["role"] == "system" and "json" in p["messages"][0]["content"]
    assert "nan_loss" in p["messages"][1]["content"]
    assert "system" not in p and "output_config" not in p


def test_deepseek_cost_maths():
    m = 1_000_000
    usage = {"prompt_cache_hit_tokens": m, "prompt_cache_miss_tokens": m, "completion_tokens": m}
    assert math.isclose(deepseek.usage_usd("deepseek-v4-pro", usage), 0.044 + 1.32 + 3.96)  # peak by default
    assert math.isclose(deepseek.usage_usd("deepseek-v4-pro", usage, peak=False), 0.022 + 0.66 + 1.98)
    with pytest.raises(ValueError, match="no price"):
        deepseek.rates("deepseek-unknown")


def test_deepseek_runner_answers_and_resumes(tmp_path: Path):
    calls: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append(body)
        assert body["thinking"] == {"type": "disabled"}
        return _ds_answer(json.dumps(GOOD_RATIONALE))

    items = _ds_items(5)
    raw = tmp_path / "deepseek.answers.jsonl"
    runner = deepseek.CappedDeepSeekRunner(_ds_client(handler), raw, max_usd=5.0, workers=3, log=lambda _: None)
    spent = runner.run(items)
    assert len(calls) == 5 and len(runner.answered_ids()) == 5
    assert math.isclose(spent, 5 * (900 * 1.32 + 400 * 3.96) / 1e6, rel_tol=1e-3)

    # A second run with the same file sends nothing and keeps the spend it already recorded.
    again = deepseek.CappedDeepSeekRunner(_ds_client(handler), raw, max_usd=5.0, log=lambda _: None)
    assert math.isclose(again.run(items), spent) and len(calls) == 5


def test_deepseek_cap_is_never_passed(tmp_path: Path):
    items = _ds_items(40)
    worst = deepseek.worst_case_usd(items[0])
    cap = worst * 6.5
    runner = deepseek.CappedDeepSeekRunner(
        _ds_client(lambda req: _ds_answer(json.dumps(GOOD_RATIONALE), completion=1500)),
        tmp_path / "a.jsonl",
        max_usd=cap,
        workers=4,
        log=lambda _: None,
    )
    with pytest.raises(batch.CapReached):
        runner.run(items)
    assert runner.spent <= cap
    assert 0 < len(runner.answered_ids()) < 40


def test_deepseek_unknown_outcomes_are_charged_in_full(tmp_path: Path):
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    items = _ds_items(1)
    runner = deepseek.CappedDeepSeekRunner(_ds_client(handler), tmp_path / "a.jsonl", max_usd=1.0, log=lambda _: None)
    runner.run(items)
    assert math.isclose(runner.spent, deepseek.worst_case_usd(items[0]), rel_tol=1e-3)
    assert runner.answered_ids() == set()


def test_deepseek_answers_flow_into_collect(tmp_path: Path):
    rows = [_window_row("nan", f"{c}:final") for c in "abcd"]
    dataset.write_jsonl(tmp_path / "windows.jsonl.gz", rows)
    replies = {
        "a": _ds_answer(json.dumps(GOOD_RATIONALE)),
        "b": _ds_answer('{"evidence": ["loss became nan at step 60"], "root', finish="length"),
        "c": _ds_answer("", finish="content_filter"),
        "d": httpx.Response(400, json={"error": {"message": "bad request"}}),
    }

    def handler(req: httpx.Request) -> httpx.Response:
        content = json.loads(req.content)["messages"][1]["content"]
        for key, resp in replies.items():
            if content.endswith(f" marker-{key}"):
                return resp
        raise AssertionError("unexpected window")

    items = [teacher.deepseek_request_for(r) for r in rows]
    for item, key in zip(items, "abcd", strict=True):  # the custom id is not sent, so tag each request
        item.params["messages"][1]["content"] += f" marker-{key}"
    raw = tmp_path / "teacher" / "deepseek.answers.jsonl"
    raw.parent.mkdir()
    runner = deepseek.CappedDeepSeekRunner(_ds_client(handler), raw, max_usd=1.0, workers=1, log=lambda _: None)
    runner.run(items)
    counts = teacher.collect(tmp_path, [tmp_path / "teacher" / "answers.jsonl", raw], tmp_path / "rationales.jsonl")
    out = {r["id"]: r for r in dataset.read_jsonl(tmp_path / "rationales.jsonl")}
    assert counts == {"ok": 1, "rejected": 3, "missing": 0}
    assert out["a:final"]["ok"]
    assert out["b:final"]["reason"] == "cut off at max_tokens"
    assert out["c:final"]["reason"] == "refused"
    assert out["d:final"]["reason"].startswith("HTTP 400")


def test_deepseek_plan_is_free_and_bounded():
    items = _ds_items(10, "deepseek-flash")
    pl = deepseek.plan(items, 8.0, teacher.EXPECTED_OUTPUT_TOKENS)
    assert pl.requests == 10 and pl.expected_offpeak_usd <= pl.expected_peak_usd <= pl.worst_case_usd
    assert pl.fit_in_cap_expected == 10


def test_teacher_cli_runs_deepseek(tmp_path: Path, monkeypatch, capsys):
    dataset.write_jsonl(tmp_path / "windows.jsonl.gz", [_window_row("nan", f"{c}:final") for c in "abc"])
    client = _ds_client(lambda req: _ds_answer(json.dumps(GOOD_RATIONALE)))
    monkeypatch.setattr(deepseek, "client_from_env", lambda: client)
    assert teacher.main(["run", "--provider", "deepseek", "--data", str(tmp_path), "--max-usd", "0.50"]) == 0
    out = capsys.readouterr().out
    assert "'ok': 3" in out
    assert (tmp_path / "teacher" / "deepseek.answers.jsonl").exists()


def test_deepseek_key_comes_only_from_the_environment(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY"):
        deepseek.client_from_env()


# -- evals -------------------------------------------------------------------------------


def test_scoring():
    rows = [_window_row(k, f"r{i}:final", "test") for i, k in enumerate([None, "nan", "oom", "lr_spike"])]
    preds = evals.predict_local("rules", rows, "http://unused")
    s = evals.score(rows, preds)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0 and s["onset"] == 1.0 and s["grounded"] == 1.0

    wrong = [dict(p) for p in preds]
    wrong[1] = {"id": wrong[1]["id"], "ok": False, "error": "x"}
    s = evals.score(rows, wrong)
    assert s["valid"] == 0.75 and s["accuracy"] == 0.75
    assert s["per_class"]["nan_loss"]["recall"] == 0.0


def test_anthropic_answers_are_parsed():
    d = template(make_input(None), "healthy", None)
    ok, err = evals.parse_answer({"type": "succeeded", "stop_reason": "end_turn", "text": d.model_dump_json()})
    assert ok == d and err is None
    assert evals.parse_answer({"type": "succeeded", "stop_reason": "refusal", "text": ""}) == (None, "refusal")
    assert evals.parse_answer(None) == (None, "no answer")


# -- the live tool --------------------------------------------------------------------


def _seed_run(app, fake_backend, kind: str | None) -> str:
    run = app.service.launch("diag")
    h = history(kind)
    rows = [(s, key, v) for key, series in h["metrics"].items() for s, v in series]
    app.service.store.add_metrics(run.id, rows)
    fake_backend.log_lines[f"fake-{run.id}"] = h["logs"]
    fake_backend.finish(run.id, h["exit_code"])
    return run.id


def test_service_diagnoses_with_rules_by_default(app, fake_backend):
    run_id = _seed_run(app, fake_backend, "stall")
    result = app.service.diagnose(run_id)
    assert result.diagnosed_by == "rules" and result.fallback_reason is None
    assert result.diagnosis.failure_class == "data_stall"
    assert result.diagnosis.onset_step == ONSET


class StubDiagnoser:
    name = "ollama:stub"

    def __init__(self, answer=None, error: str | None = None) -> None:
        self.answer, self.error = answer, error

    def diagnose(self, inp):
        if self.error:
            raise DiagnoserError(self.error)
        return self.answer


def test_model_answer_is_used_when_it_holds_up(app, fake_backend):
    run_id = _seed_run(app, fake_backend, "oom")
    answer = RuleDiagnoser().diagnose(app.service.diagnosis_input(run_id))
    app.service.diagnoser = StubDiagnoser(answer)
    result = app.service.diagnose(run_id)
    assert result.diagnosed_by == "ollama:stub" and result.fallback_reason is None


@pytest.mark.parametrize(
    ("stub", "reason"),
    [
        (StubDiagnoser(error="could not reach Ollama"), "could not reach Ollama"),
        ("made_up", "not in the run's history"),
        ("wrong_action", "wrong action"),
    ],
)
def test_rules_take_over_when_the_model_fails(app, fake_backend, stub, reason):
    run_id = _seed_run(app, fake_backend, "oom")
    good = RuleDiagnoser().diagnose(app.service.diagnosis_input(run_id))
    if stub == "made_up":
        stub = StubDiagnoser(good.model_copy(update={"evidence": ["memory hit 12345 GiB at step 777"]}))
    elif stub == "wrong_action":
        stub = StubDiagnoser(good.model_copy(update={"action": "continue"}))
    app.service.diagnoser = stub
    result = app.service.diagnose(run_id)
    assert result.diagnosed_by == "rules"
    assert reason in result.fallback_reason
    assert result.diagnosis.failure_class == "oom"


@pytest.mark.anyio
async def test_diagnose_run_tool(app, fake_backend):
    from mcp import Client

    run_id = _seed_run(app, fake_backend, "preemption")
    async with Client(app.mcp) as client:
        got = await client.call_tool("diagnose_run", {"run_id": run_id})
        assert not got.is_error, got.content
        out = got.structured_content
        assert out["diagnosis"]["failure_class"] == "preemption"
        assert out["diagnosis"]["action"] == "resume_from_checkpoint"
        missing = await client.call_tool("diagnose_run", {"run_id": "nope"})
        assert missing.is_error


def test_unknown_diagnoser_setting_is_refused():
    from gpuops.config import Settings
    from gpuops.service import RunService

    with pytest.raises(ValueError, match="unknown diagnoser"):
        RunService(Settings(diagnoser="magic"), store=SimpleNamespace(db=None), backend=None)  # type: ignore[arg-type]


def test_training_examples_put_the_answer_in_the_completion(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("sft", Path(__file__).parents[1] / "training" / "sft.py")
    sft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sft)
    row = _window_row("oom")
    target, _ = dataset.target_for(row)
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(dataset.chat_example(row, target)) + "\n")
    [ex] = sft.load_split(path)
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert Diagnosis.model_validate_json(ex["completion"][0]["content"]) == target


# -- distributed training and Modal ---------------------------------------------------------


def _load_training(name: str):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "training" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"gpuops_training_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_global_batch_is_the_same_at_any_gpu_count():
    sft = _load_training("sft")
    for world, accum in [(1, 4), (2, 2), (4, 1)]:
        assert sft.grad_accum_for(16, 4, world) == accum
        assert 4 * world * sft.grad_accum_for(16, 4, world) == 16
    with pytest.raises(SystemExit, match="not a multiple"):
        sft.grad_accum_for(16, 4, 8)


def test_dist_env_defaults_to_one_process(monkeypatch):
    sft = _load_training("sft")
    for var in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(var, raising=False)
    assert sft.dist_env() == (1, 0, 0)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert sft.dist_env() == (4, 3, 3)


def test_ollama_on_modal_gets_proxy_headers(monkeypatch):
    from gpuops.diagnose.ollama import modal_proxy_headers

    monkeypatch.delenv("GPUOPS_OLLAMA_MODAL_KEY", raising=False)
    monkeypatch.delenv("GPUOPS_OLLAMA_MODAL_SECRET", raising=False)
    assert modal_proxy_headers() == {}
    monkeypatch.setenv("GPUOPS_OLLAMA_MODAL_KEY", "wk-1")
    monkeypatch.setenv("GPUOPS_OLLAMA_MODAL_SECRET", "ws-2")
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(req.headers)
        answer = template(make_input("nan"), "nan_loss", ONSET).model_dump_json()
        return httpx.Response(200, json={"message": {"content": answer}})

    transport = httpx.MockTransport(handler)
    d = OllamaDiagnoser("m", "https://x.modal.run", transport=transport, headers=modal_proxy_headers())
    d.diagnose(make_input("nan"))
    assert seen["modal-key"] == "wk-1" and seen["modal-secret"] == "ws-2"


def test_modal_cost_estimate_bounds():
    pytest.importorskip("modal")
    app = _load_training("modal_app")
    cpu, mem = app._resources(4)
    rate = app._rate_per_s("L4", 4, cpu, mem / 1024)
    assert math.isclose(rate, 4 * 0.000206 + cpu * 0.0000131 + 64 * 0.00000222)
    with pytest.raises(SystemExit, match="unknown GPU"):
        app._rate_per_s("H900", 1, 2, 16)


def test_modal_entrypoints_start_nothing_without_yes(capsys):
    """`modal run` draws a spinner over input(), so there is no prompt: no --yes means a dry run."""
    pytest.importorskip("modal")
    app = _load_training("modal_app")
    assert app._confirm(True, "x") is True
    assert app._confirm(False, "training/modal_app.py::main") is False
    assert "modal run training/modal_app.py::main --yes" in capsys.readouterr().out
    for entry in (app.main, app.bench):
        with (
            mock.patch.object(app, "_build_sft", return_value={"train.jsonl": b"x" * 3000}),
            mock.patch.object(app, "fetch_base") as fetch,
            mock.patch.object(app, "train") as train,
            mock.patch.object(app, "bench_one") as bench_one,
        ):
            entry.info.raw_f()
        fetch.remote.assert_not_called()
        train.with_options.assert_not_called()
        bench_one.with_options.assert_not_called()


def test_hard_set_sits_outside_the_training_ranges():
    import random

    train = [
        dataset.sample_spec(random.Random(i), k, i) for i in range(200) for k in ("lr_spike", "bad_shard", "stall")
    ]
    hard = dataset.sample_hard_specs(23)
    assert len(hard) == sum(dataset.HARD_ALLOCATION.values())
    assert all(h["run_id"].startswith("hard-") for h in hard)
    train_shapes = {(t["config"]["n_layer"], t["config"]["n_embd"], t["config"]["block_size"]) for t in train}
    assert all(
        (h["config"]["n_layer"], h["config"]["n_embd"], h["config"]["block_size"]) not in train_shapes for h in hard
    )

    def faults(specs, kind, key):
        return [s["fault"][key] for s in specs if s["fault"] and s["fault"]["kind"] == kind]

    def spiked_lr(specs):
        return [
            s["config"]["lr"] * s["fault"]["factor"] for s in specs if s["fault"] and s["fault"]["kind"] == "lr_spike"
        ]

    train_lr = spiked_lr(train)
    assert all(lr < min(train_lr) or lr > max(train_lr) for lr in spiked_lr(hard))
    assert max(faults(hard, "bad_shard", "duration_steps")) < min(faults(train, "bad_shard", "duration_steps"))
    assert max(faults(hard, "bad_shard", "fraction")) < min(faults(train, "bad_shard", "fraction"))
    single = [s["fault"]["seconds"] for s in train if s["fault"] and s["fault"].get("stall_steps") == 1]
    hard_single = [s["fault"]["seconds"] for s in hard if s["fault"] and s["fault"].get("stall_steps") == 1]
    assert max(hard_single) < min(single)
    assert max(faults(hard, "stall", "stall_steps")) > max(faults(train, "stall", "stall_steps"))


def test_v2_faults_leave_no_marker_and_stalls_miss_checkpoints():
    import random

    specs = dataset.sample_specs(7) + dataset.sample_hard_specs(23)
    assert all(s["hide_lr"] for s in specs)
    for s in specs:
        f = s["fault"]
        if f and f["kind"] == "stall":
            assert f["quiet"]
            every = s["config"]["checkpoint_every"]
            assert all(step % every for step in range(f["at_step"], f["at_step"] + f["stall_steps"]))
    assert all(s["config"]["ckpt_pause_s"] > 0 and s["config"]["hiccup_prob"] > 0 for s in specs)
    rng = random.Random(1)
    assert dataset._stall_start(rng, 40, 60, 3, 25) % 25 not in (0, 24, 23)


def test_hidden_lr_moves_the_onset_to_the_first_step_it_shows():
    lines = [f"step {i} loss {3.0 - i * 0.01:.4f} grad_norm 1 lr 0.001 step_time 4ms" for i in range(1, 60)]
    rec = {"config": CONFIG, "exit_code": 0, "lines": lines, "fault": {"kind": "lr_spike", "at_step": 30}}
    assert dataset.parse_run(rec)[0]["lr"]
    assert dataset.onset(rec) == 30
    hidden = {**rec, "hide_lr": True}
    assert dataset.parse_run(hidden)[0]["lr"] == []
    assert dataset.onset(hidden) == 31
    # Nothing in the loss moved, so the run can't be labelled lr_spike.
    assert not dataset.fault_shows({**hidden, "run_id": "x"})


def test_outlier_lines_group_runs_of_steps_and_name_the_median():
    from gpuops.diagnose.window import outlier_lines

    loss = {s: 2.0 for s in range(1, 101)}
    loss[40] = 3.0
    for s in (70, 71, 72):
        loss[s] = 5.0
    t = {s: 0.01 for s in range(1, 101)}
    t[50] = 0.5
    t[80] = t[81] = 0.2
    lines = outlier_lines({"loss": loss, "step_time": t})
    assert lines[0].startswith("slow steps, over 4x the median step time of 10 ms")
    assert "step 50 (500 ms)" in lines[0] and "steps 80-81 (up to 200 ms)" in lines[0]
    assert "step 40 (3 against 2)" in lines[1] and "steps 70-72 (up to 5 against 2)" in lines[1]
    assert outlier_lines({"loss": {s: 2.0 for s in range(1, 50)}, "step_time": {}}) == []


def test_hard_windows_all_land_in_the_hard_split_and_bad_healthy_runs_are_dropped():
    good = {
        "config": CONFIG,
        "fault": None,
        "exit_code": 0,
        "lines": [
            "step 1 loss 3.0 grad_norm 1 lr 0.001 step_time 4ms",
            "step 2 loss 2.0 grad_norm 1 lr 0.001 step_time 4ms",
        ],
    }
    diverged = {
        **good,
        "lines": [
            "step 1 loss 2.0 grad_norm 1 lr 0.001 step_time 4ms",
            "step 2 loss 9.0 grad_norm 1 lr 0.001 step_time 4ms",
        ],
    }
    assert dataset.clean_healthy(good) and not dataset.clean_healthy(diverged)
    assert not dataset.clean_healthy({**good, "exit_code": 1})
    rows = list(dataset.build_windows([{**good, "run_id": "hard-healthy-000", "config": CONFIG}], split="hard"))
    assert rows and {r["split"] for r in rows} == {"hard"}


def test_gpu_eval_parses_wrapped_json_the_same_for_every_model():
    eval_hf = _load_training("eval_hf")
    d = Diagnosis(
        failure_class="healthy",
        onset_step=None,
        evidence=["step 5 loss 2.1"],
        root_cause="Fine.",
        action="continue",
        recommended_action="Keep going.",
        confidence=0.9,
    ).model_dump_json()
    for text in (d, f"```json\n{d}\n```", f"Here it is: {d} Hope that helps."):
        assert eval_hf.parse(text).failure_class == "healthy"
    with pytest.raises(Exception):  # noqa: B017 - any validation error is a scored miss
        eval_hf.parse("no json here")


def test_eval_limit_samples_across_the_whole_split():
    from gpuops.diagnose.evals import test_rows

    rows = test_rows(Path("data/diagnosis"), "test", 40)
    assert len(rows) == 40 and len({r["id"] for r in rows}) == 40
    assert len({r["label"]["failure_class"] for r in rows}) == 7


def test_eval_batches_resume_and_score_once_every_window_is_answered(tmp_path):
    import shutil

    from gpuops.diagnose import evals

    data = tmp_path / "d"
    shutil.copytree("data/diagnosis", data, ignore=shutil.ignore_patterns("hard", "evals", "runs.jsonl.gz"))
    args = ["run", "--backend", "rules", "--data", str(data), "--limit", "10", "--batch", "4"]
    for _ in range(2):
        evals.main(args)
        assert not (data / "evals" / "rules.score.json").exists()
    evals.main(args)
    assert len((data / "evals" / "rules.test.10.batches.jsonl").read_text().splitlines()) == 10
    assert json.loads((data / "evals" / "rules.score.json").read_text())["score"]["n"] == 10


def test_model_input_never_names_the_injected_fault():
    """The generator's run names say which fault was injected, and an injected OOM's traceback
    runs through faults.py. Neither may reach the model, or it reads the label off the input."""
    from gpuops.diagnose.schema import DiagnosisInput

    data = Path(__file__).resolve().parents[1] / "data" / "diagnosis"
    for path in (data / "windows.jsonl.gz", data / "hard" / "windows.jsonl.gz"):
        for row in dataset.read_jsonl(path):
            text = render(DiagnosisInput.model_validate(row["input"]))
            assert row["run_id"] not in text, row["id"]
            for tell in ("lr_spike", "bad_shard", "faults.py", "self.fault", "ds-", "hard-"):
                assert tell not in text, (row["id"], tell)


def test_scrub_logs_renames_the_run_and_drops_injector_frames():
    logs = [
        "run ds-oom-000: 1 params",
        "Traceback (most recent call last):",
        '  File "/x/train.py", line 217, in main',
        "    return trainer.train()",
        '  File "/x/train.py", line 132, in train',
        "    self.fault.before_step(step)",
        '  File "/x/faults.py", line 71, in before_step',
        '    raise MemoryError("oom")',
        "MemoryError: out of memory",
    ]
    out = dataset.scrub_logs(logs, "ds-oom-000")
    assert out[0] == f"run {dataset.public_run_id('ds-oom-000')}: 1 params"
    assert out[-1] == "MemoryError: out of memory"
    assert not any("faults.py" in ln or "self.fault" in ln for ln in out)
    assert '  File "/x/train.py", line 217, in main' in out
