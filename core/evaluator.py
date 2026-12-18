"""自动化评分与 Bad Case 归因模块。"""

import json
import re
from collections import Counter

from pydantic import ValidationError

from .schemas import ClassifyOutput, ExtractOutput

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def strip_code_fence(text: str) -> str:
    """剥离模型输出外层可能包裹的 Markdown 代码块，提取纯 JSON 片段。"""
    s = (text or "").strip()
    m = _FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    return s


def _norm_order_id(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "无", "未提供"}:
        return None
    return s.upper()


def _parse_expected_json(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw or str(raw).strip() in {"", "nan"}:
        return {}
    return json.loads(str(raw))


def _parse_keywords(raw) -> list[str]:
    if not raw or str(raw).strip() in {"", "nan"}:
        return []
    return [kw.strip() for kw in str(raw).replace("，", ",").split(",") if kw.strip()]


def evaluate_sample(sample: dict, raw_output: str, api_error: str | None = None) -> dict:
    """对单条模型回复进行格式校验、字段准确度判定与错误归因。"""
    task_type = str(sample["task_type"]).strip()
    base = {
        "sample_id": str(sample["sample_id"]),
        "task_type": task_type,
        "input_text": str(sample["input_text"]),
        "expected": str(sample.get("expected_json") or sample.get("required_keywords") or ""),
        "raw_output": raw_output or "",
        "raw_json_valid": None,
        "schema_valid": None,
        "accuracy_pass": False,
        "error_type": "PASS",
        "error_detail": "",
    }

    if api_error:
        base["error_type"] = "API_ERROR"
        base["error_detail"] = api_error
        if task_type in {"extract", "classify"}:
            base["raw_json_valid"] = False
            base["schema_valid"] = False
        return base

    if task_type == "qa":
        keywords = _parse_keywords(sample.get("required_keywords"))
        text = raw_output or ""
        missing = [kw for kw in keywords if kw not in text]
        if text.strip() and not missing:
            base["accuracy_pass"] = True
            base["error_type"] = "PASS"
        else:
            base["accuracy_pass"] = False
            base["error_type"] = "KEYWORD_MISS"
            base["error_detail"] = f"缺少关键词: {', '.join(missing)}" if missing else "模型返回为空"
        return base

    # 以下为结构化 JSON 任务：extract / classify
    raw_text = (raw_output or "").strip()
    try:
        json.loads(raw_text)
        raw_json_valid = True
    except (json.JSONDecodeError, TypeError):
        raw_json_valid = False
    base["raw_json_valid"] = raw_json_valid

    cleaned = strip_code_fence(raw_text)
    try:
        parsed_dict = json.loads(cleaned)
        if not isinstance(parsed_dict, dict):
            raise ValueError("JSON 顶层不是对象")
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        base["schema_valid"] = False
        base["error_type"] = "FORMAT_ERROR"
        base["error_detail"] = f"无法解析为 JSON 对象: {exc}"
        return base

    schema_cls = ExtractOutput if task_type == "extract" else ClassifyOutput
    try:
        validated = schema_cls.model_validate(parsed_dict)
        base["schema_valid"] = True
    except ValidationError as exc:
        base["schema_valid"] = False
        base["error_type"] = "SCHEMA_ERROR"
        first_err = exc.errors()[0]
        loc = ".".join(str(x) for x in first_err.get("loc", []))
        base["error_detail"] = f"字段校验失败({loc}): {first_err.get('msg')}"
        return base

    expected = _parse_expected_json(sample.get("expected_json"))
    mismatches = []
    if task_type == "extract":
        if _norm_order_id(validated.order_id) != _norm_order_id(expected.get("order_id")):
            mismatches.append(f"order_id 期望={expected.get('order_id')} 实际={validated.order_id}")
        if validated.issue_type != expected.get("issue_type"):
            mismatches.append(f"issue_type 期望={expected.get('issue_type')} 实际={validated.issue_type}")
        if validated.urgency != expected.get("urgency"):
            mismatches.append(f"urgency 期望={expected.get('urgency')} 实际={validated.urgency}")
    elif task_type == "classify":
        if validated.sentiment != expected.get("sentiment"):
            mismatches.append(f"sentiment 期望={expected.get('sentiment')} 实际={validated.sentiment}")

    if mismatches:
        base["accuracy_pass"] = False
        base["error_type"] = "CONTENT_WRONG"
        base["error_detail"] = "; ".join(mismatches)
        return base

    base["accuracy_pass"] = True
    if not raw_json_valid:
        # 语义答对了，但外层套了 Markdown 代码块，严格 JSON 解析场景会报错
        base["error_type"] = "FENCE_WRAPPED"
        base["error_detail"] = "内容正确，但包含 Markdown 代码块包裹"
    else:
        base["error_type"] = "PASS"
    return base


def summarize_results(records: list[dict]) -> dict:
    """汇总一轮评测的核心指标（JSON 合规率只统计结构化任务，避免被 qa 任务稀释）。"""
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "strict_json_rate": 0.0,
            "schema_pass_rate": 0.0,
            "accuracy_rate": 0.0,
            "avg_latency_ms": 0.0,
            "total_tokens": 0,
            "by_task": {},
            "error_counts": {},
        }

    json_rows = [r for r in records if r.get("raw_json_valid") is not None]
    strict_json_rate = (
        sum(1 for r in json_rows if r["raw_json_valid"]) / len(json_rows) * 100
        if json_rows
        else 0.0
    )
    schema_pass_rate = (
        sum(1 for r in json_rows if r.get("schema_valid")) / len(json_rows) * 100
        if json_rows
        else 0.0
    )
    accuracy_rate = sum(1 for r in records if r.get("accuracy_pass")) / total * 100
    avg_latency_ms = sum(float(r.get("latency_ms", 0.0)) for r in records) / total
    total_tokens = sum(int(r.get("total_tokens", 0)) for r in records)

    by_task = {}
    for t in sorted({r["task_type"] for r in records}):
        sub = [r for r in records if r["task_type"] == t]
        by_task[t] = {
            "count": len(sub),
            "accuracy_rate": round(sum(1 for r in sub if r.get("accuracy_pass")) / len(sub) * 100, 1),
        }

    error_counts = dict(Counter(r.get("error_type", "UNKNOWN") for r in records))
    return {
        "total": total,
        "strict_json_rate": round(strict_json_rate, 1),
        "schema_pass_rate": round(schema_pass_rate, 1),
        "accuracy_rate": round(accuracy_rate, 1),
        "avg_latency_ms": round(avg_latency_ms, 1),
        "total_tokens": total_tokens,
        "by_task": by_task,
        "error_counts": error_counts,
    }
