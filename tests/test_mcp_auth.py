"""Phase 2 over MCP: who may call what, spend approvals, and long-running tasks."""

from __future__ import annotations

import contextlib
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, ClassVar, Literal

import anyio
import pytest
from mcp import Client
from mcp.client.extension import ClientExtension, ResultClaim
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.shared.exceptions import MCPError
from mcp_types import CallToolResult, ElicitResult, InputRequiredResult, Request, RequestParams, Result
from pydantic import ConfigDict, Field

from gpuops.auth import ADMIN, READ, SPEND, WRITE
from gpuops.models import TrainConfig
from gpuops.tasks import IDENTIFIER

pytestmark = pytest.mark.anyio

SMALL = {"max_steps": 50}


@contextlib.contextmanager
def signed_in(subject: str, *scopes: str, team: str | None = None) -> Iterator[None]:
    """Act as a caller with a verified token. The server task inherits this context."""
    claims = {"team": team} if team else {}
    token = AccessToken(token="t", client_id="test-client", scopes=list(scopes), subject=subject, claims=claims)
    reset = auth_context_var.set(AuthenticatedUser(token))
    try:
        yield
    finally:
        auth_context_var.reset(reset)


@contextlib.asynccontextmanager
async def client_as(app, subject: str, *scopes: str, **kw: Any) -> AsyncIterator[Client]:
    with signed_in(subject, *scopes):
        async with Client(app.mcp, **kw) as c:
            yield c


def answering(approve: bool, seen: list[str] | None = None):
    async def on_elicit(ctx, params):
        if seen is not None:
            seen.append(params.message)
        return ElicitResult(action="accept", content={"approve": approve})

    return on_elicit


# -- scopes -------------------------------------------------------------------


async def test_read_only_token_sees_and_calls_only_read_tools(app):
    async with client_as(app, "viewer", READ) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert "get_run" in names and "estimate_cost" in names
        assert not names & {"launch_run", "cancel_run", "rollback_run", "set_budget"}
        denied = await c.call_tool("launch_run", {"name": "x"})
        assert denied.is_error
        assert "runs:write" in denied.content[0].text


async def test_token_without_read_cannot_read_resources(app):
    async with client_as(app, "nobody") as c:
        assert (await c.list_tools()).tools == []
        with pytest.raises(MCPError):
            await c.read_resource("cluster://queue")


async def test_runs_are_invisible_to_other_callers(app):
    async with client_as(app, "alice", READ, WRITE) as c:
        run = (await c.call_tool("launch_run", {"name": "a", "config": SMALL})).structured_content
    async with client_as(app, "bob", READ, WRITE) as c:
        got = await c.call_tool("get_run", {"run_id": run["id"]})
        assert got.is_error and "no run" in got.content[0].text
        assert (await c.call_tool("list_runs", {})).structured_content["runs"] == []
        cancel = await c.call_tool("cancel_run", {"run_id": run["id"]})
        assert cancel.is_error
    async with client_as(app, "root", ADMIN) as c:
        assert (await c.call_tool("get_run", {"run_id": run["id"]})).structured_content["owner"] == "alice"


async def test_only_admin_sets_budgets(app):
    async with client_as(app, "alice", READ, WRITE, SPEND) as c:
        assert (await c.call_tool("set_budget", {"subject": "alice", "limit_usd": 999})).is_error
    async with client_as(app, "root", ADMIN) as c:
        ok = await c.call_tool("set_budget", {"subject": "alice", "limit_usd": 1})
        assert ok.structured_content["limit_usd"] == 1


# -- approval -----------------------------------------------------------------


async def test_free_launch_asks_nobody(app):
    asked: list[str] = []
    async with client_as(app, "alice", READ, WRITE, elicitation_callback=answering(True, asked)) as c:
        result = await c.call_tool("launch_run", {"name": "free", "config": SMALL})
    assert not result.is_error and asked == []


async def test_paid_launch_asks_the_user_with_the_cost(app, fake_backend):
    asked: list[str] = []
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True, asked)) as c:
        result = await c.call_tool("launch_run", args)
    assert not result.is_error, result.content
    run = result.structured_content
    est = app.service.estimate(TrainConfig(**SMALL), "gpu-test")
    assert len(asked) == 1
    assert f"${est.max_usd:,.2f}" in asked[0] and "gpu-test" in asked[0]
    assert run["approved_usd"] == pytest.approx(est.max_usd)
    assert len(fake_backend.submitted) == 1


async def test_declined_approval_starts_nothing(app, fake_backend):
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(False)) as c:
        result = await c.call_tool("launch_run", args)
    assert result.is_error and "did not approve" in result.content[0].text
    assert fake_backend.submitted == []


async def test_paid_launch_without_spend_scope_is_refused_before_asking(app, fake_backend):
    asked: list[str] = []
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "carol", READ, WRITE, elicitation_callback=answering(True, asked)) as c:
        result = await c.call_tool("launch_run", args)
    assert result.is_error and "gpu:spend" in result.content[0].text
    assert fake_backend.submitted == []


async def _approved_retry(c: Client, args: dict) -> tuple[InputRequiredResult, dict]:
    first = await c.session.call_tool("launch_run", args, allow_input_required=True)
    assert isinstance(first, InputRequiredResult)
    assert first.input_requests and first.request_state
    responses = {k: ElicitResult(action="accept", content={"approve": True}) for k in first.input_requests}
    return first, responses


async def test_an_approval_works_once(app, fake_backend):
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as c:
        first, responses = await _approved_retry(c, args)
        ok = await c.session.call_tool("launch_run", args, input_responses=responses, request_state=first.request_state)
        assert not ok.is_error
        with pytest.raises(MCPError, match="already used"):
            await c.session.call_tool("launch_run", args, input_responses=responses, request_state=first.request_state)
    assert len(fake_backend.submitted) == 1


async def test_an_approval_cannot_be_moved_to_a_bigger_run(app, fake_backend):
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as c:
        first, responses = await _approved_retry(c, args)
        bigger = {**args, "config": {"max_steps": 50_000}}
        with pytest.raises(MCPError):
            await c.session.call_tool(
                "launch_run", bigger, input_responses=responses, request_state=first.request_state
            )
    assert fake_backend.submitted == []


async def test_an_approval_cannot_be_used_by_someone_else(app, fake_backend):
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as c:
        first, responses = await _approved_retry(c, args)
    async with client_as(app, "mallory", READ, WRITE, SPEND, elicitation_callback=answering(True)) as c:
        with pytest.raises(MCPError):
            await c.session.call_tool("launch_run", args, input_responses=responses, request_state=first.request_state)
    assert fake_backend.submitted == []


async def test_over_budget_paid_launch_is_refused_even_when_approved(app, fake_backend):
    app.service.ledger.set_limit("alice", 0.01)
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as c:
        result = await c.call_tool("launch_run", args)
    assert result.is_error and "budget" in result.content[0].text
    assert fake_backend.submitted == []


async def test_estimate_and_budget_tools(app):
    async with client_as(app, "alice", READ) as c:
        est = await c.call_tool("estimate_cost", {"config": SMALL, "resource_class": "gpu-test"})
        assert est.structured_content["needs_approval"] is True
        budget = await c.call_tool("get_budget", {})
        assert budget.structured_content == {
            "subject": "alice",
            "limit_usd": 5.0,
            "spent_usd": 0.0,
            "held_usd": 0.0,
            "remaining_usd": 5.0,
        }
        classes = await c.read_resource("cluster://resource-classes")
        assert "gpu-test" in classes.contents[0].text


# -- tasks extension ----------------------------------------------------------


class TaskIdParams(RequestParams):
    model_config = ConfigDict(populate_by_name=True)
    task_id: str = Field(alias="taskId")


class GetTask(Request[TaskIdParams, Literal["tasks/get"]]):
    method: Literal["tasks/get"] = "tasks/get"
    params: TaskIdParams
    name_param: ClassVar[str | None] = "taskId"


class CancelTask(Request[TaskIdParams, Literal["tasks/cancel"]]):
    method: Literal["tasks/cancel"] = "tasks/cancel"
    params: TaskIdParams
    name_param: ClassVar[str | None] = "taskId"


class TaskResult(Result):
    model_config = ConfigDict(extra="allow")


class CreateTask(Result):
    model_config = ConfigDict(extra="allow")
    result_type: Literal["task"] = "task"
    task_id: str
    status: str


class TasksClient(ClientExtension):
    """Just enough of a tasks client: polls tasks/get until the task is done."""

    identifier = IDENTIFIER

    def claims(self):
        async def resolve(task: CreateTask, cctx) -> CallToolResult:
            while True:
                got = await cctx.session.send_request(GetTask(params=TaskIdParams(task_id=task.task_id)), TaskResult)
                data = got.model_dump(by_alias=True, mode="json")
                if data["status"] in ("completed", "failed", "cancelled"):
                    return CallToolResult.model_validate(data.get("result") or {"content": [], "isError": True})
                await anyio.sleep(0.01)

        return [ResultClaim(result_type="task", model=CreateTask, resolve=resolve, method="tools/call")]


async def _task(c: Client, request_cls: type, task_id: str) -> dict:
    result = await c.session.send_request(request_cls(params=TaskIdParams(task_id=task_id)), TaskResult)
    return result.model_dump(by_alias=True, mode="json")


async def test_launch_returns_a_task_when_the_client_asks(app, fake_backend):
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        created = await c.session.call_tool("launch_run", {"name": "t", "config": SMALL}, allow_claimed=True)
        assert isinstance(created, CreateTask)
        data = created.model_dump(by_alias=True, mode="json")
        assert data["resultType"] == "task" and data["status"] == "working"
        task_id = data["taskId"]
        assert len(task_id) > 30

        polled = await _task(c, GetTask, task_id)
        assert polled["status"] == "working" and "result" not in polled

        run_id = fake_backend.submitted[-1].run_id
        fake_backend.finish(run_id)
        done = await _task(c, GetTask, task_id)
        assert done["status"] == "completed"
        assert done["result"]["structuredContent"]["status"] == "succeeded"
        assert done["result"]["isError"] is False


async def test_failed_run_is_a_completed_task_with_an_error_result(app, fake_backend):
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        created = await c.session.call_tool("launch_run", {"name": "t", "config": SMALL}, allow_claimed=True)
        task_id = created.model_dump(by_alias=True)["taskId"]
        fake_backend.finish(fake_backend.submitted[-1].run_id, code=1)
        done = await _task(c, GetTask, task_id)
        assert done["status"] == "completed" and done["result"]["isError"] is True


async def test_cancel_a_task_stops_the_run(app, fake_backend):
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        created = await c.session.call_tool("launch_run", {"name": "t", "config": SMALL}, allow_claimed=True)
        task_id = created.model_dump(by_alias=True)["taskId"]
        await _task(c, CancelTask, task_id)
        assert (await _task(c, GetTask, task_id))["status"] == "cancelled"
    assert fake_backend.cancelled


async def test_tasks_are_private_to_their_caller(app):
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        created = await c.session.call_tool("launch_run", {"name": "t", "config": SMALL}, allow_claimed=True)
        task_id = created.model_dump(by_alias=True)["taskId"]
    async with client_as(app, "bob", READ, WRITE, extensions=[TasksClient()]) as c:
        with pytest.raises(MCPError, match="Unknown or expired"):
            await _task(c, GetTask, task_id)
        with pytest.raises(MCPError):
            await _task(c, CancelTask, task_id)


async def test_tasks_need_the_client_declaration(app):
    async with client_as(app, "alice", READ, WRITE) as c:
        plain = await c.call_tool("launch_run", {"name": "t", "config": SMALL})
        assert plain.structured_content["status"] == "running"
        with pytest.raises(MCPError) as err:
            await _task(c, GetTask, "task_whatever")
    assert err.value.error.code == -32021


async def test_a_tasks_client_gets_the_final_result_by_polling(app, fake_backend):
    async def finish_soon() -> None:
        while not fake_backend.submitted:
            await anyio.sleep(0.01)
        await anyio.sleep(0.05)
        fake_backend.finish(fake_backend.submitted[-1].run_id)

    async with (
        client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c,
        anyio.create_task_group() as tg,
    ):
        tg.start_soon(finish_soon)
        with anyio.fail_after(10):
            result = await c.call_tool("launch_run", {"name": "t", "config": SMALL})
    assert result.structured_content["status"] == "succeeded"


async def test_expired_task_is_unknown(app):
    run = app.service.launch("x")
    task = app.tasks.create("alice", "launch_run", run.id, ttl_ms=1)
    time.sleep(0.01)
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        with pytest.raises(MCPError, match="Unknown or expired"):
            await _task(c, GetTask, task.id)


async def test_replicas_with_shared_keys_honour_each_others_approvals_once(app, settings, fake_backend):
    """Behind a load balancer the retry can land on another replica. With shared keys and one
    database it works there, and it still works only once across both."""
    if app.db.dialect != "sqlite":
        pytest.skip("one shared-database case is enough")
    from dataclasses import replace

    from gpuops.db import Database
    from gpuops.server import App

    keyed = replace(settings, state_keys=("k" * 32,))
    a = App(keyed, backend=fake_backend, db=app.db)
    b = App(keyed, backend=fake_backend, db=Database(settings.database_url))
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(a, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as ca:
        first, responses = await _approved_retry(ca, args)
        async with client_as(b, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as cb:
            ok = await cb.session.call_tool(
                "launch_run", args, input_responses=responses, request_state=first.request_state
            )
            assert not ok.is_error
        with pytest.raises(MCPError, match="already used"):
            await ca.session.call_tool("launch_run", args, input_responses=responses, request_state=first.request_state)
    b.db.close()
    assert len(fake_backend.submitted) == 1


async def test_without_shared_keys_another_replica_rejects_the_approval(app, settings, fake_backend):
    from gpuops.server import App

    other = App(settings, backend=fake_backend, db=app.db)
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as ca:
        first, responses = await _approved_retry(ca, args)
    async with client_as(other, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True)) as cb:
        with pytest.raises(MCPError):
            await cb.session.call_tool("launch_run", args, input_responses=responses, request_state=first.request_state)
    assert fake_backend.submitted == []


async def test_a_client_that_cannot_ask_gets_a_clear_refusal(app, fake_backend):
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND) as c:  # no elicitation callback
        result = await c.call_tool("launch_run", args)
    assert result.is_error and "cannot show an approval prompt" in result.content[0].text
    assert fake_backend.submitted == []


async def test_nobody_is_asked_to_approve_what_would_be_refused_anyway(app):
    asked: list[str] = []
    app.service.ledger.set_limit("alice", 0.01)
    args = {"name": "paid", "config": SMALL, "resource_class": "gpu-test"}
    async with client_as(app, "alice", READ, WRITE, SPEND, elicitation_callback=answering(True, asked)) as c:
        assert (await c.call_tool("launch_run", args)).is_error
    async with client_as(app, "carol", READ, WRITE, elicitation_callback=answering(True, asked)) as c:
        assert (await c.call_tool("launch_run", args)).is_error
    assert asked == []


async def test_a_task_survives_a_client_restart(app, fake_backend):
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        created = await c.session.call_tool("launch_run", {"name": "t", "config": SMALL}, allow_claimed=True)
        task_id = created.model_dump(by_alias=True)["taskId"]
    fake_backend.finish(fake_backend.submitted[-1].run_id)
    async with client_as(app, "alice", READ, WRITE, extensions=[TasksClient()]) as c:
        assert (await _task(c, GetTask, task_id))["status"] == "completed"
