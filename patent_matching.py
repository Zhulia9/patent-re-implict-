# coding: utf-8
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import jieba

import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

# ===================== 基础路径与参数 =====================
# Excel 在 D:/yinixng/yinxing.xlsx
BASE_DIR = r"D:/yinxing"
EXCEL_PATH = os.path.join(BASE_DIR, "yinxing.xlsx")

# 本地 BERT 模型路径（按你之前下载的位置改）
MODEL_PATH = r"D:/yinxing/bert-base-chinese"  # 若你复制到了别处，改成对应路径

# 归一化权重
ALPHA = 0.7  # Score = ALPHA * Accuracy + (1 - ALPHA) * BM25_norm
MAX_LEN = 512

# ===================== 隐性需求要素（你提供的） =====================
DEMAND_TERMS_IMPLICIT = {
    "材料": ["新能源车电池", "三元锂", "磷酸铁锂"],
    "方法": [],          # 隐性阶段缺失则留空
    "功效": [],
    "产品": [],
    "应用": ["新能源车电池回收"],
}

# 关键词集合 K（隐性范畴 + 供给方案关键词），你提供的整串
KEYWORDS_K = [
    "有色金属冶炼","基础化学原料制造","有色金属","污水处理","电磁感应","冷却套管","二氧化硫","绝缘材料","温度传感器",
    "废水处理","氮氧化物","有毒气体","冶金","应用化学","材料化学","金属材料","分割","合并","嵌套","动态化",
    "周期性作用","反馈","自服务","复制","等势性","物理化学参数改变","相态转变","不对称","预加反作用",
    "预先防范","有效作用的连续性","变害为益","抛弃或再生","热膨胀","抽取","曲面化","柔性壳体","多孔材料","复合材料",
    "低成本替代","惰性环境"
]

# ===================== 加载 BERT =====================
print("加载 BERT 模型中...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertModel.from_pretrained(MODEL_PATH).to(device)
model.eval()
hidden_size = model.config.hidden_size

def get_text_embedding(text: str) -> np.ndarray:
    """BERT 编码，平均池化，返回 [hidden_size]；空文本返回全零向量。"""
    if not isinstance(text, str) or text.strip() == "":
        return np.zeros(hidden_size, dtype=np.float32)
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        last_hidden = out.last_hidden_state  # [1, seq_len, hidden]
        emb = last_hidden.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return emb

# ===================== ① 隐性需求要素语义向量（仅对非空要素） =====================
print("构建隐性需求要素向量...")
implicit_vecs = {}   # key -> vector
present_keys = []    # 记录哪些要素是“非空”的（用于后续平均）
for key, terms in DEMAND_TERMS_IMPLICIT.items():
    terms = [t for t in terms if isinstance(t, str) and t.strip() != ""]
    if len(terms) == 0:
        continue
    vecs = [get_text_embedding(t) for t in terms]
    implicit_vecs[key] = np.mean(vecs, axis=0)
    present_keys.append(key)

if len(present_keys) == 0:
    raise ValueError("隐性需求要素全部为空，至少需要提供一类非空要素。")

print(f"用于内容准确度计算的要素类别：{present_keys}")

# ===================== ② 读取专利数据 =====================
if not os.path.exists(EXCEL_PATH):
    raise FileNotFoundError(f"找不到 Excel：{EXCEL_PATH}")

print("读取专利数据...")
df = pd.read_excel(EXCEL_PATH)
expected_cols = {"patent_id", "patent_content"}
missing = expected_cols - set(map(str, df.columns))
if missing:
    raise KeyError(f"缺少必要列：{missing}；当前列名：{list(df.columns)}")

df["patent_content"] = df["patent_content"].astype(str).fillna("")

# ===================== ③ 构建 BM25 语料（分词） =====================
print("构建 BM25 语料...")
# 文档分词
docs_tokens = [list(jieba.cut(text)) for text in df["patent_content"].tolist()]
bm25 = BM25Okapi(docs_tokens)

# 查询分词（KEYWORDS_K 可直接作为词，亦可分词以覆盖复合词）
# 这里为了提高召回，既使用原关键词，也加入分词结果去重
query_tokens = set(KEYWORDS_K)
for kw in KEYWORDS_K:
    for seg in jieba.cut(kw):
        query_tokens.add(seg)
query_tokens = [t for t in query_tokens if t and isinstance(t, str)]

# 计算 BM25 得分
print("计算 BM25 得分...")
bm25_scores = bm25.get_scores(query_tokens)  # np.array, shape=(n_docs,)

# 归一化 BM25 到 [0, 1]
bm25_min = float(np.min(bm25_scores))
bm25_max = float(np.max(bm25_scores))
if bm25_max - bm25_min < 1e-12:
    bm25_norm = np.zeros_like(bm25_scores, dtype=np.float32)
else:
    bm25_norm = ((bm25_scores - bm25_min) / (bm25_max - bm25_min)).astype(np.float32)

# ===================== ④ BERT 向量化专利，计算内容准确度 =====================
print("BERT 编码专利并计算内容准确度...")
doc_vecs = []
for text in tqdm(df["patent_content"], desc="编码专利文本"):
    doc_vecs.append(get_text_embedding(text))
doc_vecs = np.array(doc_vecs)  # [N, hidden]

# 对每条专利，计算“仅对非空要素”的相似度，并取均值作为 Accuracy
accuracies = []
sim_detail = {f"Sim_{k}": [] for k in present_keys}

for i in range(len(df)):
    vdoc = doc_vecs[i]
    sims_this = []
    for k in present_keys:
        vq = implicit_vecs[k]
        if np.allclose(vq, 0) or np.allclose(vdoc, 0):
            sim = 0.0
        else:
            sim = float(cosine_similarity([vq], [vdoc])[0][0])
        sims_this.append(sim)
        sim_detail[f"Sim_{k}"].append(sim)
    acc = float(np.mean(sims_this)) if len(sims_this) > 0 else 0.0
    accuracies.append(acc)

accuracies = np.array(accuracies, dtype=np.float32)

# ===================== ⑤ 综合得分 =====================
scores = ALPHA * accuracies + (1 - ALPHA) * bm25_norm

# ===================== ⑥ 导出结果 =====================
print("导出结果...")
out = pd.DataFrame({
    "patent_id": df["patent_id"],
    "Accuracy": accuracies,
    "BM25_raw": bm25_scores,
    "BM25_norm": bm25_norm,
    "Score": scores
})
# 附带每类要素的相似度（仅非空要素）
for k in present_keys:
    out[f"Sim_{k}"] = sim_detail[f"Sim_{k}"]

out = out.sort_values("Score", ascending=False).reset_index(drop=True)

OUT_PATH = os.path.join(BASE_DIR, "implicit_scores.xlsx")
out.to_excel(OUT_PATH, index=False, engine="openpyxl")

print(f"\n隐性需求评分完成，已保存：{OUT_PATH}")
print("\nTop 10（按 Score 降序）：")
print(out.head(10)[["patent_id", "Accuracy", "BM25_norm", "Score"]])
