"""批量评测执行入口：并发调用模型、逐条写入 JSONL、输出汇总与对比 Excel。"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from .evaluator import evaluate_sample, summarize_results
from .llm_client import DeepSeekClient

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_samples(dataset_path: Path, limit: int | None = None) -> list[dict]:
    df = pd.read_excel(dataset_path, dtype=str).fillna("")
    records = df.to_dict(orient="records")
    return records[:limit] if limit else records


def load_prompts(prompts_path: Path, version: str) -> dict[str, str]:
    with open(prompts_path, encoding="utf-8") as f:
        all_prompts = yaml.safe_load(f)
    if version not in all_prompts:
        raise KeyError(f"prompts.yaml 中不存在版本 {version!r}，可选：{list(all_prompts.keys())}")
    return all_prompts[version]


def render_prompt(template: str, input_text: str) -> str:
    # 只替换 {input_text}，避免 Prompt 示例里出现 JSON 花括号触发 str.format 报错
    return template.replace("{input_text}", input_text)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_evaluation(
    *,
    dataset_path: Path,
    prompts_path: Path,
    prompt_version: str,
    output_path: Path,
    client,
    workers: int = 3,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    samples = load_samples(dataset_path, limit=limit)
    templates = load_prompts(prompts_path, prompt_version)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _eval_one(sample: dict) -> dict:
        task_type = sample["task_type"].strip()
        prompt = render_prompt(templates[task_type], sample["input_text"])
        resp = client.chat(prompt)
        result = evaluate_sample(sample, resp.content, api_error=resp.error)
        result["prompt_version"] = prompt_version
        result["latency_ms"] = resp.latency_ms
        result["prompt_tokens"] = resp.prompt_tokens
        result["completion_tokens"] = resp.completion_tokens
        result["total_tokens"] = resp.total_tokens
        return result

    results_by_id: dict[str, dict] = {}
    # 逐条落盘 JSONL，跑大模型长批次时中途断网不会丢失已完成记录
    with open(output_path, "w", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            future_map = {pool.submit(_eval_one, s): s["sample_id"] for s in samples}
            for fut in as_completed(future_map):
                rec = fut.result()
                results_by_id[rec["sample_id"]] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    ordered = [results_by_id[s["sample_id"]] for s in samples if s["sample_id"] in results_by_id]
    # 同步导出简明 CSV，可直接用 dqcheck 做两轮评测回归差异比对
    brief_path = output_path.with_name(f"{output_path.stem}_brief.csv")
    pd.DataFrame(
        [
            {
                "sample_id": r["sample_id"],
                "task_type": r["task_type"],
                "accuracy_pass": str(r["accuracy_pass"]),
                "error_type": r["error_type"],
            }
            for r in ordered
        ]
    ).to_csv(brief_path, index=False, encoding="utf-8-sig")

    summary = summarize_results(ordered)
    return ordered, summary


def export_compare_excel(v1_path: Path, v2_path: Path, out_excel: Path) -> Path:
    r1 = load_jsonl(v1_path)
    r2 = load_jsonl(v2_path)
    s1 = summarize_results(r1)
    s2 = summarize_results(r2)

    overview_df = pd.DataFrame(
        [
            {
                "指标": "严格 JSON 合规率(%)",
                "v1": s1["strict_json_rate"],
                "v2": s2["strict_json_rate"],
                "变化(v2-v1)": round(s2["strict_json_rate"] - s1["strict_json_rate"], 1),
            },
            {
                "指标": "Schema 通过率(%)",
                "v1": s1["schema_pass_rate"],
                "v2": s2["schema_pass_rate"],
                "变化(v2-v1)": round(s2["schema_pass_rate"] - s1["schema_pass_rate"], 1),
            },
            {
                "指标": "综合准确率(%)",
                "v1": s1["accuracy_rate"],
                "v2": s2["accuracy_rate"],
                "变化(v2-v1)": round(s2["accuracy_rate"] - s1["accuracy_rate"], 1),
            },
            {
                "指标": "平均响应耗时(ms)",
                "v1": s1["avg_latency_ms"],
                "v2": s2["avg_latency_ms"],
                "变化(v2-v1)": round(s2["avg_latency_ms"] - s1["avg_latency_ms"], 1),
            },
            {
                "指标": "总 Token 消耗",
                "v1": s1["total_tokens"],
                "v2": s2["total_tokens"],
                "变化(v2-v1)": s2["total_tokens"] - s1["total_tokens"],
            },
        ]
    )

    m1 = {r["sample_id"]: r for r in r1}
    m2 = {r["sample_id"]: r for r in r2}
    detail_rows = []
    for sid in sorted(set(m1) | set(m2)):
        a = m1.get(sid, {})
        b = m2.get(sid, {})
        detail_rows.append(
            {
                "sample_id": sid,
                "task_type": a.get("task_type") or b.get("task_type"),
                "input_text": a.get("input_text") or b.get("input_text"),
                "expected": a.get("expected") or b.get("expected"),
                "v1_error": a.get("error_type", ""),
                "v2_error": b.get("error_type", ""),
                "v1_output": a.get("raw_output", ""),
                "v2_output": b.get("raw_output", ""),
                "v2_detail": b.get("error_detail", ""),
            }
        )
    detail_df = pd.DataFrame(detail_rows)
    bad_df = detail_df[(detail_df["v1_error"] != "PASS") | (detail_df["v2_error"] != "PASS")]

    out_excel.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="指标对比", index=False)
        bad_df.to_excel(writer, sheet_name="异常与差异样本", index=False)
        detail_df.to_excel(writer, sheet_name="全量明细", index=False)
    return out_excel


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="大模型 Prompt 批量自动化评测工具")
    parser.add_argument("--prompt-version", default="v1", help="prompts.yaml 中的版本号，默认 v1")
    parser.add_argument(
        "--dataset",
        default=str(ROOT_DIR / "datasets" / "eval_samples.xlsx"),
        help="评测样本 Excel 路径",
    )
    parser.add_argument(
        "--prompts",
        default=str(ROOT_DIR / "config" / "prompts.yaml"),
        help="Prompt 配置文件路径",
    )
    parser.add_argument("--output", default=None, help="JSONL 输出路径，默认 outputs/eval_<version>.jsonl")
    parser.add_argument("--workers", type=int, default=3, help="并发线程数，默认 3")
    parser.add_argument("--limit", type=int, default=None, help="仅评测前 N 条样本（调试用）")
    parser.add_argument(
        "--export-compare",
        nargs=2,
        metavar=("V1_JSONL", "V2_JSONL"),
        help="直接对比两份 JSONL 并导出 Excel 报告",
    )
    args = parser.parse_args(argv)

    if args.export_compare:
        out_xlsx = ROOT_DIR / "outputs" / "summary_compare.xlsx"
        export_compare_excel(Path(args.export_compare[0]), Path(args.export_compare[1]), out_xlsx)
        print(f"对比报表已导出: {out_xlsx}")
        return 0

    try:
        client = DeepSeekClient()
    except ValueError as exc:
        print(f"[错误] {exc}")
        return 2

    out_path = (
        Path(args.output)
        if args.output
        else ROOT_DIR / "outputs" / f"eval_{args.prompt_version}.jsonl"
    )
    _, summary = run_evaluation(
        dataset_path=Path(args.dataset),
        prompts_path=Path(args.prompts),
        prompt_version=args.prompt_version,
        output_path=out_path,
        client=client,
        workers=args.workers,
        limit=args.limit,
    )

    print(f"== 评测完成 ({args.prompt_version}) ==")
    print(
        f"样本数: {summary['total']} | 严格JSON合规率: {summary['strict_json_rate']}% | "
        f"Schema通过率: {summary['schema_pass_rate']}% | 综合准确率: {summary['accuracy_rate']}%"
    )
    print(f"平均耗时: {summary['avg_latency_ms']} ms | 总 Token: {summary['total_tokens']}")
    print(f"错误分布: {summary['error_counts']}")
    print(f"结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
