"""评分器、统计汇总与批量执行链路的本地单元测试（不消耗真实 API 额度）。"""

import json

import pandas as pd

from core.evaluator import evaluate_sample, strip_code_fence, summarize_results
from core.llm_client import LLMResponse
from core.runner import export_compare_excel, load_jsonl, render_prompt, run_evaluation


def test_strip_code_fence_variants():
    assert strip_code_fence('{"a": 1}') == '{"a": 1}'
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('好的，结果如下：\n```\n{"a": 1}\n```') == '{"a": 1}'


def test_extract_exact_pass():
    sample = {
        "sample_id": "EXT_001",
        "task_type": "extract",
        "input_text": "订单OD1001屏幕碎了",
        "expected_json": json.dumps({"order_id": "OD1001", "issue_type": "质量故障", "urgency": "高"}),
    }
    raw = '{"order_id": "od1001", "issue_type": "质量故障", "urgency": "高"}'
    res = evaluate_sample(sample, raw)
    assert res["raw_json_valid"] is True
    assert res["schema_valid"] is True
    assert res["accuracy_pass"] is True
    assert res["error_type"] == "PASS"


def test_extract_null_order_id_pass():
    sample = {
        "sample_id": "EXT_004",
        "task_type": "extract",
        "input_text": "发顺丰吗",
        "expected_json": json.dumps({"order_id": None, "issue_type": "咨询其他", "urgency": "低"}),
    }
    raw = '{"order_id": null, "issue_type": "咨询其他", "urgency": "低"}'
    res = evaluate_sample(sample, raw)
    assert res["accuracy_pass"] is True and res["error_type"] == "PASS"


def test_extract_hallucinated_order_id_fails():
    sample = {
        "sample_id": "EXT_004",
        "task_type": "extract",
        "input_text": "发顺丰吗",
        "expected_json": json.dumps({"order_id": None, "issue_type": "咨询其他", "urgency": "低"}),
    }
    raw = '{"order_id": "OD999999", "issue_type": "咨询其他", "urgency": "低"}'
    res = evaluate_sample(sample, raw)
    assert res["schema_valid"] is True
    assert res["accuracy_pass"] is False
    assert res["error_type"] == "CONTENT_WRONG"


def test_extract_markdown_fence_marked_as_fence_wrapped():
    sample = {
        "sample_id": "EXT_001",
        "task_type": "extract",
        "input_text": "订单OD1001坏了",
        "expected_json": json.dumps({"order_id": "OD1001", "issue_type": "质量故障", "urgency": "高"}),
    }
    raw = '```json\n{"order_id": "OD1001", "issue_type": "质量故障", "urgency": "高"}\n```'
    res = evaluate_sample(sample, raw)
    assert res["raw_json_valid"] is False
    assert res["schema_valid"] is True
    assert res["accuracy_pass"] is True
    assert res["error_type"] == "FENCE_WRAPPED"


def test_extract_invalid_enum_schema_error():
    sample = {
        "sample_id": "EXT_001",
        "task_type": "extract",
        "input_text": "很急",
        "expected_json": json.dumps({"order_id": None, "issue_type": "质量故障", "urgency": "高"}),
    }
    raw = '{"order_id": null, "issue_type": "质量故障", "urgency": "非常紧急"}'
    res = evaluate_sample(sample, raw)
    assert res["raw_json_valid"] is True
    assert res["schema_valid"] is False
    assert res["error_type"] == "SCHEMA_ERROR"


def test_extract_non_json_format_error():
    sample = {
        "sample_id": "EXT_001",
        "task_type": "extract",
        "input_text": "很急",
        "expected_json": json.dumps({"order_id": None, "issue_type": "质量故障", "urgency": "高"}),
    }
    res = evaluate_sample(sample, "订单号没有提到，属于质量故障，比较紧急。")
    assert res["raw_json_valid"] is False
    assert res["schema_valid"] is False
    assert res["error_type"] == "FORMAT_ERROR"


def test_classify_pass_and_wrong_sentiment():
    sample = {
        "sample_id": "CLS_016",
        "task_type": "classify",
        "input_text": "打开碎成拼图，真有你们的",
        "expected_json": json.dumps({"sentiment": "负面"}),
    }
    ok = evaluate_sample(sample, '{"sentiment": "负面", "reason": "存在反讽，实际反馈破损"}')
    assert ok["accuracy_pass"] is True and ok["error_type"] == "PASS"

    bad = evaluate_sample(sample, '{"sentiment": "正面", "reason": "夸奖快递快"}')
    assert bad["accuracy_pass"] is False and bad["error_type"] == "CONTENT_WRONG"


def test_classify_short_reason_fails_schema():
    sample = {
        "sample_id": "CLS_001",
        "task_type": "classify",
        "input_text": "很好",
        "expected_json": json.dumps({"sentiment": "正面"}),
    }
    res = evaluate_sample(sample, '{"sentiment": "正面", "reason": "好"}')
    assert res["schema_valid"] is False and res["error_type"] == "SCHEMA_ERROR"


def test_qa_keyword_hit_and_miss():
    sample = {
        "sample_id": "QA_001",
        "task_type": "qa",
        "input_text": "几天无理由退货？",
        "required_keywords": "7天,完好",
    }
    ok = evaluate_sample(sample, "支持7天无理由退货，需保持商品完好不影响二次销售。")
    assert ok["raw_json_valid"] is None
    assert ok["accuracy_pass"] is True and ok["error_type"] == "PASS"

    miss = evaluate_sample(sample, "收到货7天内都可以退。")
    assert miss["accuracy_pass"] is False and miss["error_type"] == "KEYWORD_MISS"
    assert "完好" in miss["error_detail"]


def test_api_error_recorded():
    sample = {
        "sample_id": "EXT_001",
        "task_type": "extract",
        "input_text": "测试",
        "expected_json": "{}",
    }
    res = evaluate_sample(sample, "", api_error="APITimeoutError: timed out")
    assert res["error_type"] == "API_ERROR"
    assert res["accuracy_pass"] is False
    assert res["raw_json_valid"] is False


def test_summarize_excludes_qa_from_json_denominator():
    records = [
        {"task_type": "extract", "raw_json_valid": True, "schema_valid": True, "accuracy_pass": True, "latency_ms": 500, "total_tokens": 100, "error_type": "PASS"},
        {"task_type": "classify", "raw_json_valid": False, "schema_valid": True, "accuracy_pass": True, "latency_ms": 700, "total_tokens": 120, "error_type": "FENCE_WRAPPED"},
        {"task_type": "qa", "raw_json_valid": None, "schema_valid": None, "accuracy_pass": False, "latency_ms": 600, "total_tokens": 80, "error_type": "KEYWORD_MISS"},
    ]
    s = summarize_results(records)
    assert s["total"] == 3
    assert s["strict_json_rate"] == 50.0   # 1/2，不包含 qa
    assert s["schema_pass_rate"] == 100.0  # 2/2
    assert s["accuracy_rate"] == 66.7      # 2/3
    assert s["avg_latency_ms"] == 600.0
    assert s["total_tokens"] == 300


def test_render_prompt_preserves_json_braces():
    tpl = '示例：{"a": 1}\n输入：{input_text}'
    assert render_prompt(tpl, "你好") == '示例：{"a": 1}\n输入：你好'


def test_runner_pipeline_and_compare_excel_with_fake_client(tmp_path):
    ds = tmp_path / "samples.xlsx"
    pd.DataFrame(
        [
            {
                "sample_id": "EXT_1",
                "task_type": "extract",
                "input_text": "订单OD1坏了",
                "expected_json": json.dumps({"order_id": "OD1", "issue_type": "质量故障", "urgency": "高"}, ensure_ascii=False),
                "required_keywords": "",
            },
            {
                "sample_id": "QA_1",
                "task_type": "qa",
                "input_text": "几天退货？",
                "expected_json": "",
                "required_keywords": "7天,完好",
            },
        ]
    ).to_excel(ds, index=False)

    prompts_file = tmp_path / "prompts.yaml"
    prompts_file.write_text(
        "v1:\n  extract: 'E:{input_text}'\n  qa: 'Q:{input_text}'\n"
        "v2:\n  extract: 'E2:{input_text}'\n  qa: 'Q2:{input_text}'\n",
        encoding="utf-8",
    )

    class FakeClient:
        def __init__(self, wrapped: bool):
            self.wrapped = wrapped

        def chat(self, prompt: str) -> LLMResponse:
            if prompt.startswith("E"):
                body = '{"order_id": "OD1", "issue_type": "质量故障", "urgency": "高"}'
                content = f"```json\n{body}\n```" if self.wrapped else body
            else:
                content = "支持7天退货，要求商品完好。"
            return LLMResponse(content=content, latency_ms=120.0, prompt_tokens=30, completion_tokens=20)

    out1 = tmp_path / "eval_v1.jsonl"
    out2 = tmp_path / "eval_v2.jsonl"
    _, s1 = run_evaluation(
        dataset_path=ds,
        prompts_path=prompts_file,
        prompt_version="v1",
        output_path=out1,
        client=FakeClient(wrapped=True),
        workers=2,
    )
    _, s2 = run_evaluation(
        dataset_path=ds,
        prompts_path=prompts_file,
        prompt_version="v2",
        output_path=out2,
        client=FakeClient(wrapped=False),
        workers=2,
    )

    assert s1["strict_json_rate"] == 0.0 and s2["strict_json_rate"] == 100.0
    assert len(load_jsonl(out1)) == 2
    assert (tmp_path / "eval_v1_brief.csv").exists()

    cmp_xlsx = tmp_path / "compare.xlsx"
    export_compare_excel(out1, out2, cmp_xlsx)
    assert cmp_xlsx.exists()
    sheets = pd.ExcelFile(cmp_xlsx).sheet_names
    assert sheets == ["指标对比", "异常与差异样本", "全量明细"]
