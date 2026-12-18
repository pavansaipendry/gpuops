"""Writes dashboards/gpuops.json. Edit the panels here, then run: python build_dashboard.py

Metric names are the OpenTelemetry ones from src/gpuops/telemetry.py as the collector's
Prometheus exporter renames them (dots to underscores, unit and _total suffixes). Gauges that
read the shared database are reported by every replica, so they are taken with max().
"""

from __future__ import annotations

import json
from pathlib import Path

PROM = {"type": "prometheus", "uid": "prometheus"}
JAEGER = {"type": "jaeger", "uid": "jaeger"}

panels: list[dict] = []
_id = 0
_y = 0


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def row(title: str) -> None:
    global _y
    panels.append(
        {
            "type": "row",
            "title": title,
            "id": _next_id(),
            "collapsed": False,
            "gridPos": {"x": 0, "y": _y, "w": 24, "h": 1},
        }
    )
    _y += 1


def panel(
    kind: str,
    title: str,
    targets: list[tuple[str, str]],
    *,
    x: int,
    w: int,
    h: int = 8,
    unit: str | None = None,
    desc: str = "",
    options: dict | None = None,
    new_row: bool = False,
) -> None:
    global _y
    fc: dict = {"defaults": {}, "overrides": []}
    if unit:
        fc["defaults"]["unit"] = unit
    panels.append(
        {
            "type": kind,
            "title": title,
            "description": desc,
            "id": _next_id(),
            "datasource": PROM,
            "gridPos": {"x": x, "y": _y, "w": w, "h": h},
            "fieldConfig": fc,
            "options": options or {},
            "targets": [
                {"refId": chr(65 + i), "datasource": PROM, "expr": expr, "legendFormat": legend}
                for i, (expr, legend) in enumerate(targets)
            ],
        }
    )
    if x + w >= 24:
        _y += h


STAT = {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "area"}

row("Overview")
panel(
    "stat",
    "Tool calls / s",
    [("sum(rate(gpuops_tool_calls_total[1m]))", "")],
    x=0,
    w=5,
    h=4,
    unit="reqps",
    options=STAT,
)
panel(
    "stat",
    "Tool errors (5m)",
    [('sum(increase(gpuops_tool_calls_total{outcome!="ok"}[5m])) or vector(0)', "")],
    x=5,
    w=5,
    h=4,
    options=STAT,
    desc="Calls that ended in a tool error or a protocol error.",
)
panel(
    "stat",
    "p95 tool latency",
    [("histogram_quantile(0.95, sum by (le) (rate(gpuops_tool_duration_seconds_bucket[5m])))", "")],
    x=10,
    w=5,
    h=4,
    unit="s",
    options=STAT,
)
panel(
    "stat",
    "Active runs",
    [('sum(max by (status, resource_class) (gpuops_runs{status=~"pending|queued|running"})) or vector(0)', "")],
    x=15,
    w=4,
    h=4,
    options=STAT,
)
panel(
    "stat",
    "Spent (USD)",
    [('sum(max by (subject) (gpuops_budget_usd_USD{kind="spent"}))', "")],
    x=19,
    w=5,
    h=4,
    unit="currencyUSD",
    options=STAT,
    desc="Settled spend across all callers, from the ledger.",
)

row("Tool calls")
panel(
    "timeseries",
    "Calls per second by tool",
    [("sum by (tool) (rate(gpuops_tool_calls_total[1m]))", "{{tool}}")],
    x=0,
    w=12,
    unit="reqps",
)
panel(
    "timeseries",
    "p95 latency by tool",
    [("histogram_quantile(0.95, sum by (le, tool) (rate(gpuops_tool_duration_seconds_bucket[5m])))", "{{tool}}")],
    x=12,
    w=12,
    unit="s",
)
panel(
    "timeseries",
    "Calls by replica",
    [("sum by (service_instance_id) (rate(gpuops_tool_calls_total[1m]))", "{{service_instance_id}}")],
    x=0,
    w=12,
    unit="reqps",
    desc="With round-robin balancing both replicas should carry about the same load.",
)
panel(
    "timeseries",
    "Errors by tool",
    [('sum by (tool, outcome) (rate(gpuops_tool_calls_total{outcome!="ok"}[5m]))', "{{tool}} {{outcome}}")],
    x=12,
    w=12,
    unit="reqps",
)

row("Runs and recovery")
panel(
    "timeseries",
    "Runs by status",
    [("sum by (status) (max by (status, resource_class) (gpuops_runs))", "{{status}}")],
    x=0,
    w=8,
)
panel(
    "timeseries",
    "Runs started",
    [("sum by (kind) (increase(gpuops_runs_started_total[5m]))", "{{kind}}")],
    x=8,
    w=8,
    desc="Launches and rollbacks per 5 minutes.",
)
panel("timeseries", "Metric points ingested / s", [("sum(rate(gpuops_ingest_points_total[1m]))", "points")], x=16, w=8)
panel(
    "barchart",
    "Diagnoses by failure class",
    [("sum by (failure_class) (increase(gpuops_diagnoses_total[$__range]))", "{{failure_class}}")],
    x=0,
    w=12,
    options={"xField": "failure_class", "orientation": "horizontal"},
)
panel(
    "timeseries",
    "Diagnoses by diagnostician",
    [
        (
            "sum by (diagnosed_by, fallback) (increase(gpuops_diagnoses_total[5m]))",
            "{{diagnosed_by}} fallback={{fallback}}",
        )
    ],
    x=12,
    w=12,
    desc="fallback=true means the model failed and the rules answered.",
)

row("Money")
panel(
    "timeseries",
    "Budget by caller",
    [
        ('max by (subject, kind) (gpuops_budget_usd_USD{kind!="limit"})', "{{subject}} {{kind}}"),
        ('max by (subject) (gpuops_budget_usd_USD{kind="limit"})', "{{subject}} limit"),
    ],
    x=0,
    w=12,
    unit="currencyUSD",
)
panel(
    "timeseries",
    "Spend approvals",
    [("sum by (answer) (increase(gpuops_approvals_total[5m]))", "{{answer}}")],
    x=12,
    w=12,
    desc="Approved, declined, or could not ask (the client cannot show a prompt).",
)

row("Traces")
panels.append(
    {
        "type": "table",
        "title": "Recent traces (open one to follow a tool call into the job's metrics)",
        "id": _next_id(),
        "datasource": JAEGER,
        "gridPos": {"x": 0, "y": _y, "w": 24, "h": 10},
        "targets": [{"refId": "A", "datasource": JAEGER, "queryType": "search", "service": "gpuops", "limit": 30}],
    }
)

dashboard = {
    "uid": "gpuops",
    "title": "gpuops",
    "tags": ["gpuops", "mcp"],
    "timezone": "browser",
    "schemaVersion": 39,
    "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "panels": panels,
}
out = Path(__file__).parent / "dashboards" / "gpuops.json"
out.write_text(json.dumps(dashboard, indent=2) + "\n")
print(f"wrote {out}")
