from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from sentiment.inference import MODEL_REGISTRY, get_predictor, model_information, predict_texts_all_models

st.set_page_config(page_title="中文商品评论情感分析系统", page_icon="💬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.main-title {font-size:2.25rem;font-weight:750;color:#173F5F;margin-bottom:.15rem;}
.subtitle {color:#5C6B73;font-size:1.02rem;margin-bottom:1.1rem;}
.result-card {padding:1rem 1.2rem;border-radius:.7rem;border:1px solid #D6E0E6;background:#F7FAFC;}
.small-note {color:#667780;font-size:.88rem;}
</style>""", unsafe_allow_html=True)

MODEL_LABELS = {v["display_name"]: k for k, v in MODEL_REGISTRY.items()}
EXAMPLES = {
    "正面示例": "这个商品质量很好，物流也很快，客服态度也不错，非常满意。",
    "负面示例": "质量太差了，用了一天就坏了，客服也不处理，非常失望。",
    "混合情感": "外观很漂亮，但是物流太慢了，而且用了两天就出现卡顿。",
}

def set_example(text: str) -> None:
    st.session_state["review_text"] = text

def format_score(result: dict) -> tuple[str, str]:
    if result["score_kind"] == "positive_probability":
        return f"{result['positive_probability']:.2%}", "—"
    return "—", f"{result['decision_score']:+.4f}"

st.markdown('<div class="main-title">中文电商商品评论情感分析系统</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">基于固定测试集验证的四种模型 · 输入一条商品评论，查看模型判断</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("模型设置")
    selected_label = st.selectbox("选择推理模型", list(MODEL_LABELS.keys()), index=0, key="model_selector")
    selected_model = MODEL_LABELS[selected_label]
    info = model_information(selected_model, ROOT)
    st.metric("最终测试 Accuracy", f"{info['accuracy']:.2%}")
    st.metric("最终测试 Macro-F1", f"{info['macro_f1']:.2%}")
    st.caption(MODEL_REGISTRY[selected_model]["summary"])
    st.divider()
    st.markdown("**输入预处理**")
    st.caption("统一执行 Unicode NFKC、空白规整、去除网址及可识别联系方式；BERT 类模型未包含在本项目中。")
    st.caption("神经网络模型仅取 jieba 词序列前 128 个 token；SVM 使用字符 2–4 gram。")

tab_single, tab_batch, tab_info = st.tabs(["单条评论分析", "批量分析", "模型与系统说明"])

with tab_single:
    st.subheader("输入评论")
    cols = st.columns(len(EXAMPLES))
    for col, (label, example) in zip(cols, EXAMPLES.items()):
        with col:
            st.button(label, key="example_" + label, on_click=set_example, args=(example,), width="stretch")
    if "review_text" not in st.session_state: st.session_state["review_text"] = ""
    review_text = st.text_area("中文商品评论", key="review_text", height=145, placeholder="例如：商品质量很好，但是物流有点慢，整体还算满意。")
    compare_all = st.checkbox("同时比较四种模型", value=False, key="compare_all")
    analyze_one = st.button("开始分析", type="primary", key="btn_analyze_single", width="stretch")
    if analyze_one:
        if not review_text or not review_text.strip():
            st.warning("请先输入一条评论。")
        else:
            with st.spinner("正在调用已训练模型…"):
                try:
                    if compare_all:
                        results = predict_texts_all_models([review_text], ROOT); rows = []
                        for r in results:
                            p, s = format_score(r); rows.append({"模型": r["display_name"], "预测结果": r["label"], "正面概率": p, "决策分数": s})
                        st.subheader("四种模型对比")
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                        st.caption("SVM 的决策分数大于 0 判为正面、小于 0 判为负面，它不是校准后的概率。")
                    else:
                        result = get_predictor(selected_model, ROOT).predict([review_text])[0]
                        st.subheader("预测结果")
                        if result["prediction"] == 1: st.success("正面评价（label = 1）")
                        else: st.error("负面评价（label = 0）")
                        c1, c2, c3 = st.columns(3)
                        if result["score_kind"] == "positive_probability":
                            c1.metric("正面概率", f"{result['positive_probability']:.2%}"); c2.metric("负面概率", f"{1-result['positive_probability']:.2%}"); c3.metric("判断阈值", "0.50")
                            st.progress(min(max(float(result["positive_probability"]), 0.0), 1.0))
                        else:
                            c1.metric("SVM 决策分数", f"{result['decision_score']:+.4f}"); c2.metric("判断规则", "分数 > 0 为正面"); c3.metric("分数性质", "未校准")
                            st.info("LinearSVC 输出的是未校准决策分数，只能比较正负方向，不能直接当作概率解释。")
                        with st.expander("查看模型实际使用的规范化文本"):
                            st.code(result["cleaned_text"], language=None)
                except Exception as exc:
                    st.error(f"预测失败：{exc}")

with tab_batch:
    st.subheader("批量评论预测")
    st.caption("每行输入一条评论。当前最多处理 200 条；所有结果仅用于模型演示。")
    batch_text = st.text_area("评论列表（每行一条）", key="batch_text", height=180, placeholder="这个商品很好用，非常满意。\n质量太差，用了两天就坏了。\n外观不错，但是物流太慢。")
    analyze_batch = st.button("批量分析", type="primary", key="btn_analyze_batch", width="stretch")
    if analyze_batch:
        lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not lines: st.warning("请至少输入一条评论。")
        elif len(lines) > 200: st.warning("一次最多处理 200 条评论，请拆分后重试。")
        else:
            with st.spinner(f"正在预测 {len(lines)} 条评论…"):
                try:
                    results = get_predictor(selected_model, ROOT).predict(lines); rows = []
                    for i, r in enumerate(results, 1):
                        p, s = format_score(r); rows.append({"序号": i, "评论": r["text"], "预测结果": r["label"], "正面概率": p, "决策分数": s})
                    df = pd.DataFrame(rows); pos = int((df["预测结果"] == "正面").sum()); neg = len(df) - pos
                    a, b, c = st.columns(3); a.metric("评论总数", len(df)); b.metric("预测正面", pos); c.metric("预测负面", neg)
                    st.dataframe(df, hide_index=True, width="stretch")
                    st.download_button("下载预测结果 CSV", data=df.to_csv(index=False).encode("utf-8-sig"), file_name=f"sentiment_results_{selected_model}.csv", mime="text/csv", key="download_batch")
                except Exception as exc:
                    st.error(f"批量预测失败：{exc}")

with tab_info:
    st.subheader("四种模型最终测试表现")
    info_rows = []
    for name, meta in MODEL_REGISTRY.items():
        x = model_information(name, ROOT); info_rows.append({"模型": meta["display_name"], "Accuracy": f"{x['accuracy']:.2%}", "Macro-F1": f"{x['macro_f1']:.2%}", "ROC-AUC": f"{x['roc_auc']:.2%}", "用途": meta["summary"]})
    st.dataframe(pd.DataFrame(info_rows), hide_index=True, width="stretch")
    st.markdown("""
**使用边界**

- 系统只判断评论情感为正面或负面，不预测商品类别、星级或是否真实购买。
- 模型训练数据为课程调研确定的 9 类实物商品子集；对完全未见商品类别或跨领域文本的泛化能力尚未验证。
- 训练数据含人工标签噪声，模型可能对否定、转折、反讽、极短评论产生误判。
- 神经网络模型只加载现有词表与权重；交互输入不会重新训练词表或模型参数。
""")

