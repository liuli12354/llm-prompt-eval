"""Streamlit 评测结果对比看板：展示多版本 Prompt 指标差异与 Bad Case 明细。"""

import io
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core.evaluator import summarize_results
from core.runner import load_jsonl

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("EVAL_OUTPUT_DIR", str(ROOT_DIR / "outputs")))

st.set_page_config(page_title="大模型 Prompt 评测对比看板", layout="wide")
st.title("大模型 Prompt 自动化评测对比看板")


def _parse_uploaded_jsonl(uploaded_file) -> list[dict]:
    rows = []
    for line in uploaded_file.getvalue().decode("utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _build_excel_bytes(summary_df: pd.DataFrame, diff_df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="指标汇总", index=False)
        diff_df.to_excel(writer, sheet_name="样本明细对比", index=False)
    return buf.getvalue()


with st.sidebar:
    st.header("数据源选择")
    jsonl_files = sorted(OUTPUT_DIR.glob("*.jsonl")) if OUTPUT_DIR.exists() else []
    mode = st.radio("读取方式", ["从 outputs/ 目录选择", "手动上传 JSONL 文件"])

    rows_v1: list[dict] = []
    rows_v2: list[dict] = []
    label_v1, label_v2 = "v1", "v2"

    if mode == "从 outputs/ 目录选择":
        if len(jsonl_files) < 2:
            st.info("outputs/ 目录下暂无两份可对比的 .jsonl 文件。")
        else:
            names = [p.name for p in jsonl_files]
            idx_v1 = names.index("eval_v1.jsonl") if "eval_v1.jsonl" in names else 0
            idx_v2 = names.index("eval_v2.jsonl") if "eval_v2.jsonl" in names else 1
            f1 = st.selectbox("基线版本 (v1)", names, index=idx_v1)
            f2 = st.selectbox("优化版本 (v2)", names, index=idx_v2)
            label_v1, label_v2 = Path(f1).stem, Path(f2).stem
            rows_v1 = load_jsonl(OUTPUT_DIR / f1)
            rows_v2 = load_jsonl(OUTPUT_DIR / f2)
    else:
        u1 = st.file_uploader("上传基线版本 JSONL", type=["jsonl"], key="u1")
        u2 = st.file_uploader("上传优化版本 JSONL", type=["jsonl"], key="u2")
        if u1 and u2:
            label_v1, label_v2 = Path(u1.name).stem, Path(u2.name).stem
            rows_v1 = _parse_uploaded_jsonl(u1)
            rows_v2 = _parse_uploaded_jsonl(u2)

if not rows_v1 or not rows_v2:
    st.warning("尚未加载到两份评测结果。请先在终端运行评测后再刷新页面：")
    st.code(
        "python -m core.runner --prompt-version v1\n"
        "python -m core.runner --prompt-version v2\n"
        "streamlit run app.py",
        language="powershell",
    )
    st.stop()

s1 = summarize_results(rows_v1)
s2 = summarize_results(rows_v2)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "严格 JSON 合规率",
    f"{s2['strict_json_rate']}%",
    f"{round(s2['strict_json_rate'] - s1['strict_json_rate'], 1):+.1f}%",
)
c2.metric(
    "综合准确率",
    f"{s2['accuracy_rate']}%",
    f"{round(s2['accuracy_rate'] - s1['accuracy_rate'], 1):+.1f}%",
)
c3.metric(
    "平均响应耗时",
    f"{s2['avg_latency_ms']} ms",
    f"{round(s2['avg_latency_ms'] - s1['avg_latency_ms'], 1):+.1f} ms",
    delta_color="inverse",
)
c4.metric(
    "单轮总 Token 消耗",
    f"{s2['total_tokens']}",
    f"{s2['total_tokens'] - s1['total_tokens']:+d}",
    delta_color="inverse",
)

# 按任务类型对比准确率 + 错误分布
col_left, col_right = st.columns(2)

task_rows = []
for t in sorted(set(s1["by_task"]) | set(s2["by_task"])):
    task_rows.append({"任务类型": t, "版本": label_v1, "准确率(%)": s1["by_task"].get(t, {}).get("accuracy_rate", 0)})
    task_rows.append({"任务类型": t, "版本": label_v2, "准确率(%)": s2["by_task"].get(t, {}).get("accuracy_rate", 0)})
if task_rows:
    fig_task = px.bar(
        pd.DataFrame(task_rows),
        x="任务类型",
        y="准确率(%)",
        color="版本",
        barmode="group",
        title="分任务准确率对比",
        text_auto=True,
    )
    col_left.plotly_chart(fig_task, width="stretch")

err_rows = []
for err in sorted(set(s1["error_counts"]) | set(s2["error_counts"])):
    err_rows.append({"结果类型": err, "版本": label_v1, "样本数": s1["error_counts"].get(err, 0)})
    err_rows.append({"结果类型": err, "版本": label_v2, "样本数": s2["error_counts"].get(err, 0)})
if err_rows:
    fig_err = px.bar(
        pd.DataFrame(err_rows),
        x="结果类型",
        y="样本数",
        color="版本",
        barmode="group",
        title="评测结果与 Bad Case 分布",
        text_auto=True,
    )
    col_right.plotly_chart(fig_err, width="stretch")

# 样本明细与 Bad Case 筛选
st.subheader("样本明细与 Bad Case 排查")
m1 = {r["sample_id"]: r for r in rows_v1}
m2 = {r["sample_id"]: r for r in rows_v2}
merged_rows = []
for sid in sorted(set(m1) | set(m2)):
    a = m1.get(sid, {})
    b = m2.get(sid, {})
    merged_rows.append(
        {
            "sample_id": sid,
            "task_type": a.get("task_type") or b.get("task_type"),
            "input_text": a.get("input_text") or b.get("input_text"),
            "expected": a.get("expected") or b.get("expected"),
            "v1_status": a.get("error_type", ""),
            "v2_status": b.get("error_type", ""),
            "v1_output": a.get("raw_output", ""),
            "v2_output": b.get("raw_output", ""),
            "v2_detail": b.get("error_detail", ""),
        }
    )
detail_df = pd.DataFrame(merged_rows)

f_col1, f_col2, f_col3 = st.columns(3)
selected_task = f_col1.selectbox("筛选任务类型", ["全部"] + sorted(detail_df["task_type"].unique().tolist()))
only_bad = f_col2.checkbox("仅查看存在异常或差异的样本", value=True)
only_regressed = f_col3.checkbox("仅查看退化样本（v1通过但v2失败）", value=False)

view_df = detail_df.copy()
if selected_task != "全部":
    view_df = view_df[view_df["task_type"] == selected_task]
if only_regressed:
    view_df = view_df[(view_df["v1_status"] == "PASS") & (view_df["v2_status"] != "PASS")]
elif only_bad:
    view_df = view_df[(view_df["v1_status"] != "PASS") | (view_df["v2_status"] != "PASS")]

st.dataframe(view_df, width="stretch", height=380)

summary_df = pd.DataFrame(
    [
        {"指标": "严格JSON合规率(%)", label_v1: s1["strict_json_rate"], label_v2: s2["strict_json_rate"]},
        {"指标": "Schema通过率(%)", label_v1: s1["schema_pass_rate"], label_v2: s2["schema_pass_rate"]},
        {"指标": "综合准确率(%)", label_v1: s1["accuracy_rate"], label_v2: s2["accuracy_rate"]},
        {"指标": "平均耗时(ms)", label_v1: s1["avg_latency_ms"], label_v2: s2["avg_latency_ms"]},
        {"指标": "总Token消耗", label_v1: s1["total_tokens"], label_v2: s2["total_tokens"]},
    ]
)

st.download_button(
    label="导出当前对比报表 (Excel)",
    data=_build_excel_bytes(summary_df, view_df),
    file_name="prompt_eval_compare.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
