# 中文电商商品评论情感分析系统

基于 Streamlit 的中文商品评论正负面情感分析演示系统，包含四种已训练模型：

- TF-IDF + SVM
- Embedding + LSTM
- Embedding + BiLSTM
- Embedding + BiLSTM + Attention

## 本地启动

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## 说明

本仓库只包含推理界面、推理代码和模型运行所需文件，不包含原始评论数据、训练集及逐条测试预测。模型判断仅用于课程展示，不代表对未见商品类别或跨领域文本具有充分泛化能力。
