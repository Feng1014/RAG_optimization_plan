r"""
RAG 告警多字段融合匹配（本地可跑，无外部 API）
- 输入：
    1) --rag-xlsx  包含规则侧字段：ruleName, ruleDescription, threatClass, payload（其它可选：ruleId）
    2) --new-json  包含新告警字段：alarmName, alarmType, alarmDesc, payload（可选：alarmId）
      * 支持 json 数组 或 NDJSON（逐行 JSON）
- 输出：
    --out-xlsx  匹配报告.xlsx（多工作表：summary / best_match / candidates / no_match）

特性：
- 多字段向量：payload（char n-gram）、name/desc/class（word 1-2 gram）
- 规范化：URL/HTML 解码、\xHH 还原、小写/空白折叠、**OOB 域名抽象（<rand_sub>.eTLD+1）**
- 加权融合：四路余弦相似度的加权和 + 类别精确命中微加分
- 单阈值路由：Match / Unmatch（≥ --hi 为命中）

python rag_alarm_match.py \
  --rag-xlsx ./rag.xlsx \
  --new-json ./新告警.json \
  --out-xlsx ./匹配报告.xlsx \
  --rag-header-row 1
  --hi 0.85 --topk 5 \
  --w-payload 0.40 --w-name 0.20 --w-desc 0.20 --w-class 0.20

"""

from __future__ import annotations
import argparse
import json
import math
import re
import html
from urllib.parse import unquote
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter


# --------------------- 实用函数 --------------------- #

# 常见“二级后缀”集合，用于简化 eTLD+1 估计（无需外部依赖）
_MULTI_LABEL_TLDS = {
    "co.uk", "gov.uk", "ac.uk",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.au", "net.au", "org.au",
    "com.br", "com.mx", "com.tr",
}

_DOMAIN_RE = re.compile(
    r"\b(?:[a-z0-9-]{1,63}\.)+[a-z]{2,63}\b", re.IGNORECASE)


def _guess_etld1(host: str) -> str:
    """
    轻量 eTLD+1 估计：
    - 默认：最后两段为 eTLD+1
    - 若末两段命中 _MULTI_LABEL_TLDS，则取最后三段为 eTLD+1
    """
    h = host.strip(".").lower()
    if not h or "." not in h:
        return h
    parts = h.split(".")
    if len(parts) < 2:
        return h
    tail2 = ".".join(parts[-2:])
    if tail2 in _MULTI_LABEL_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def _abstract_oob_domains(text: str) -> str:
    """
    将文本中的域名统一抽象为 <rand_sub>.eTLD+1：
    - 对于 foo.bar.example.com → <rand_sub>.example.com（或 bar.co.uk → <rand_sub>.bar.co.uk 取决于 eTLD）
    - 对已是 eTLD+1 的域名不变（example.com）
    - IP 地址不受影响（正则要求末段为字母）
    """
    if not text:
        return text

    def _repl(m: re.Match) -> str:
        host = m.group(0)
        etld1 = _guess_etld1(host)
        # 只有存在多级子域时才折叠
        if host.lower() == etld1:
            return host.lower()
        return f"<rand_sub>.{etld1}"

    # 为避免重复替换，逐次替换基于匹配回调
    return _DOMAIN_RE.sub(_repl, text)


def safe_str(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


def has_hex_escapes(s: str) -> bool:
    return bool(re.search(r"\\x[0-9A-Fa-f]{2}", s))


def normalize_text(s: str) -> str:
    """规范化：URL/HTML 解码 → 可见的 \\xHH 解码 → 小写 → **OOB 域名抽象** → 空白折叠"""
    if not s:
        return ""
    t = s
    # 最多两轮 URL 解码
    for _ in range(2):
        try:
            t2 = unquote(t)
            if t2 == t:
                break
            t = t2
        except Exception:
            break
    # HTML 实体
    try:
        t = html.unescape(t)
    except Exception:
        pass
    # 可见的 \xHH 转义（仅当模式出现时）
    if has_hex_escapes(t):
        try:
            # 只替换 \xHH 片段，避免误伤其它反斜杠
            def _hexrepl(m):
                try:
                    return bytes.fromhex(m.group(1)).decode("latin1", errors="ignore")
                except Exception:
                    return m.group(0)
            t = re.sub(r"\\x([0-9A-Fa-f]{2})", _hexrepl, t)
        except Exception:
            pass
    # 小写
    t = t.lower()

    # OOB 域名抽象：把多级/随机子域折叠为 <rand_sub>.eTLD+1
    try:
        t = _abstract_oob_domains(t)
    except Exception:
        # 任何失败都不影响继续
        pass

    # 空白折叠
    t = re.sub(r"\s+", " ", t).strip()
    return t


def infer_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    # 统一清洗列名：去首尾空白
    df.rename(columns=lambda c: safe_str(c).strip(), inplace=True)

    def _canon(s: str) -> str:
        # 只保留字母数字，统一小写；"Rule Name" / "rule_name" / "ruleName" → "rulename"
        return re.sub(r"[^a-z0-9]+", "", safe_str(s).lower())

    col_map = {_canon(c): c for c in df.columns}
    # 生成候选的规范化形态
    cand_keys = {_canon(c) for c in candidates}
    for ck in cand_keys:
        if ck in col_map:
            return col_map[ck]
    # 中文别名兜底
    zh_map = {
        "规则名称": "ruleName", "规则描述": "ruleDescription", "类别": "threatClass",
        "威胁类别": "threatClass", "payload样例": "payload", "payload示例": "payload",
        "告警名称": "alarmName", "告警类型": "alarmType", "告警描述": "alarmDesc",
    }
    for zh, std in zh_map.items():
        if zh in df.columns and _canon(std) in cand_keys:
            return zh
    return None


def load_rag_xlsx(path: str, header_row: int = 0) -> pd.DataFrame:
    # 允许指定表头所在行（0 基）
    df = pd.read_excel(path, sheet_name=0, header=header_row)
    # 尝试映射标准列
    col_payload = infer_col(df, ["payload"])
    col_rname = infer_col(df, ["ruleName", "name", "rule_name", "rule name"])
    col_rdesc = infer_col(
        df, ["ruleDescription", "desc", "rule_desc", "rule description"])
    col_class = infer_col(
        df, ["threatClass", "class", "threat", "alarmType", "alarm_type", "alarm type"])
    col_rid = infer_col(df, ["ruleId", "sid", "id"])
    col_verdict = infer_col(df, ["verdict", "disposition", "decision"])
    col_evidence = infer_col(df, ["evidence", "investigation", "triage_notes"])
    col_suggestion = infer_col(df, ["suggestion", "remediation", "playbook"])

    need = [col_payload, col_rname, col_rdesc, col_class]
    if any(c is None for c in need):
        raise ValueError(f"rag.xlsx 缺少必要列，找到：payload={col_payload}, ruleName={col_rname}, "
                         f"ruleDescription={col_rdesc}, threatClass={col_class}")

    out = pd.DataFrame({
        "ruleId": df[col_rid] if col_rid in df.columns else "",
        "ruleName": df[col_rname].map(safe_str),
        "ruleDescription": df[col_rdesc].map(safe_str),
        "threatClass": df[col_class].map(safe_str),
        "payload": df[col_payload].map(safe_str),
        "verdict": df[col_verdict].map(safe_str) if col_verdict else "",
        "evidence": df[col_evidence].map(safe_str) if col_evidence else "",
        "suggestion": df[col_suggestion].map(safe_str) if col_suggestion else "",
    })
    # 规范化视图
    out["_norm_ruleName"] = out["ruleName"].map(normalize_text)
    out["_norm_ruleDescription"] = out["ruleDescription"].map(normalize_text)
    out["_norm_threatClass"] = out["threatClass"].map(normalize_text)
    out["_norm_payload"] = out["payload"].map(normalize_text)
    # 丢弃空 payload 的行
    out = out[out["_norm_payload"].str.len() > 0].reset_index(drop=True)
    return out


def _try_json_lines(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_new_alerts(path: str) -> pd.DataFrame:
    try:
        data = json.load(open(path, "r", encoding="utf-8", errors="ignore"))
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError("JSON 格式不正确：应为数组或逐行 JSON")
    except Exception:
        data = _try_json_lines(path)

    df = pd.DataFrame(data)
    col_payload = infer_col(df, ["payload"])
    col_aname = infer_col(df, ["alarmName", "name"])
    col_atype = infer_col(df, ["alarmType", "threatClass", "class"])
    col_adesc = infer_col(df, ["alarmDesc", "desc"])
    col_aid = infer_col(df, ["alarmId", "id"])

    need = [col_payload, col_aname, col_atype, col_adesc]
    if any(c is None for c in need):
        raise ValueError(f"新告警 JSON 缺少必要字段，找到：payload={col_payload}, alarmName={col_aname}, "
                         f"alarmType={col_atype}, alarmDesc={col_adesc}")

    out = pd.DataFrame({
        "alarmId": df[col_aid] if col_aid in df.columns else "",
        "alarmName": df[col_aname].map(safe_str),
        "alarmType": df[col_atype].map(safe_str),
        "alarmDesc": df[col_adesc].map(safe_str),
        "payload": df[col_payload].map(safe_str),
    })
    out["_norm_alarmName"] = out["alarmName"].map(normalize_text)
    out["_norm_alarmType"] = out["alarmType"].map(normalize_text)
    out["_norm_alarmDesc"] = out["alarmDesc"].map(normalize_text)
    out["_norm_payload"] = out["payload"].map(normalize_text)
    # 保证有 payload
    out = out[out["_norm_payload"].str.len() > 0].reset_index(drop=True)
    return out


def build_vectorizers() -> Dict[str, TfidfVectorizer]:
    # payload 用 char n-gram，对编码/符号更稳健
    vec_payload = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1, norm="l2")
    # 名称/描述/类别：word 1-2 gram
    vec_name = TfidfVectorizer(analyzer="word", ngram_range=(
        1, 2), min_df=1, norm="l2", token_pattern=r"(?u)\b\w+\b")
    vec_desc = TfidfVectorizer(analyzer="word", ngram_range=(
        1, 2), min_df=1, norm="l2", token_pattern=r"(?u)\b\w+\b")
    vec_class = TfidfVectorizer(analyzer="word", ngram_range=(
        1, 1), min_df=1, norm="l2", token_pattern=r"(?u)\b\w+\b")
    return {"payload": vec_payload, "name": vec_name, "desc": vec_desc, "class": vec_class}


def cosine_topk(Q, D, topk: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Q: (nq, dim) CSR, D: (nd, dim) CSR
    返回：scores (nq, topk), indices (nq, topk)
    说明：避免对稀疏矩阵做花式索引导致 1D，统一转 dense 再选 top-k，并处理空候选。
    """
    S = (Q @ D.T)                # (nq, nd) sparse
    Sa = S.toarray()             # dense
    if Sa.ndim == 1:
        Sa = Sa.reshape(1, -1)   # nq==1 兜底
    nq, nd = Sa.shape
    if nd == 0:
        # 无候选/无特征，返回空 top-k（上层可根据形状处理或报更友好的错误）
        return np.zeros((nq, 0), dtype=float), np.zeros((nq, 0), dtype=int)
    k = max(1, min(topk, nd))
    ind = np.argpartition(Sa, -k, axis=1)[:, -k:]
    scores = np.take_along_axis(Sa, ind, axis=1)
    order = np.argsort(-scores, axis=1)
    topk_scores = np.take_along_axis(scores, order, axis=1)
    topk_indices = np.take_along_axis(ind, order, axis=1)
    return topk_scores, topk_indices


def fuse_scores(ws: Dict[str, float],
                s_payload: np.ndarray, s_name: np.ndarray,
                s_desc: np.ndarray, s_class: np.ndarray,
                bonus_class_match: np.ndarray) -> np.ndarray:
    """融合：四路加权 + 类别精确命中加分（0/常量）"""
    wsum = sum(ws.values())
    if wsum <= 0:
        ws = {k: 1.0 for k in ws}
        wsum = 4.0
    # 归一权重
    for k in ws:
        ws[k] = ws[k] / wsum
    S = (ws["payload"] * s_payload
         + ws["name"] * s_name
         + ws["desc"] * s_desc
         + ws["class"] * s_class
         + bonus_class_match)
    return S


def make_bonus_matrix(q_classes: List[str], d_classes: List[str], bonus: float = 0.02) -> np.ndarray:
    """简单的类别精确匹配加分；支持空值"""
    nq, nd = len(q_classes), len(d_classes)
    M = np.zeros((nq, nd), dtype=np.float32)
    for i, qc in enumerate(q_classes):
        qn = normalize_text(qc)
        if not qn:
            continue
        for j, dc in enumerate(d_classes):
            dn = normalize_text(dc)
            if qn and dn and qn == dn:
                M[i, j] = bonus
    return M


def decide_label(score: float, hi: float) -> str:
    return "MATCH" if score >= hi else "UNMATCH"


# --------------------- 主流程 --------------------- #

def main():
    ap = argparse.ArgumentParser(description="RAG 告警多字段融合匹配（本地向量 + 阈值路由）")
    ap.add_argument("--rag-xlsx", required=True)
    ap.add_argument("--new-json", required=True)
    ap.add_argument("--out-xlsx", required=True)

    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--hi", type=float, default=0.85)
    ap.add_argument("--rag-header-row", type=int, default=0,
                    help="rag.xlsx 的表头所在行（0 基索引）。例如表头在第 2 行则传 1。")

    ap.add_argument("--w-payload", type=float, default=0.40)
    ap.add_argument("--w-name", type=float, default=0.20)
    ap.add_argument("--w-desc", type=float, default=0.20)
    ap.add_argument("--w-class", type=float, default=0.20)

    args = ap.parse_args()

    rag = load_rag_xlsx(args.rag_xlsx, header_row=args.rag_header_row)
    new = load_new_alerts(args.new_json)

    if len(rag) == 0 or len(new) == 0:
        raise ValueError("输入为空：rag 或 新告警")

    vecs = build_vectorizers()

    # ---- 拟合（以 RAG 为语料） ----
    D_payload = vecs["payload"].fit_transform(rag["_norm_payload"])
    D_name = vecs["name"].fit_transform(rag["_norm_ruleName"])
    D_desc = vecs["desc"].fit_transform(rag["_norm_ruleDescription"])
    D_class = vecs["class"].fit_transform(rag["_norm_threatClass"])
    # 健康检查：若任一矩阵无列，提前报错给出可读提示
    for tag, M in [("payload", D_payload), ("name", D_name), ("desc", D_desc), ("class", D_class)]:
        if M.shape[1] == 0:
            raise ValueError(
                f"向量化后 {tag} 无特征列；请检查 rag.xlsx 的该列是否为空、--rag-header-row 是否正确、"
                f"以及规范化是否把内容清空。"
            )

    # 查询侧
    Q_payload = vecs["payload"].transform(new["_norm_payload"])
    Q_name = vecs["name"].transform(new["_norm_alarmName"])
    Q_desc = vecs["desc"].transform(new["_norm_alarmDesc"])
    Q_class = vecs["class"].transform(new["_norm_alarmType"])

    # ---- 逐字段 topk 相似度（便于诊断） ----
    k = max(args.topk, 1)
    sP, iP = cosine_topk(Q_payload, D_payload, k)
    sN, iN = cosine_topk(Q_name,    D_name,    k)
    sD, iD = cosine_topk(Q_desc,    D_desc,    k)
    sC, iC = cosine_topk(Q_class,   D_class,   k)

    # ---- 融合：先对“全量”候选计算（这里直接用矩阵乘法更直接） ----
    # 为得到全量融合分，我们需要全矩阵的四路分数；直接一次性算完
    # 注意：为节省内存，逐路乘法即可（TF-IDF 稀疏矩阵）
    S_payload = (Q_payload @ D_payload.T).toarray()
    S_name = (Q_name    @ D_name.T).toarray()
    S_desc = (Q_desc    @ D_desc.T).toarray()
    S_class = (Q_class   @ D_class.T).toarray()

    bonusM = make_bonus_matrix(new["alarmType"].tolist(),
                               rag["threatClass"].tolist(),
                               bonus=0.02)

    weights = {
        "payload": args.w_payload,
        "name": args.w_name,
        "desc": args.w_desc,
        "class": args.w_class,
    }
    S_fused = fuse_scores(weights, S_payload, S_name, S_desc, S_class, bonusM)

    # 取融合 topk（空候选时给出友好错误）
    if S_fused.shape[1] == 0:
        raise ValueError("RAG 库在融合空间中没有候选（列数为 0）。"
                         "常见原因：列名不匹配/内容为空/--rag-header-row 配置不对。")
    if k >= S_fused.shape[1]:
        k = S_fused.shape[1]
    ind = np.argpartition(S_fused, -k, axis=1)[:, -k:]
    row_idx = np.arange(S_fused.shape[0])[:, None]
    top_scores = S_fused[row_idx, ind]
    order = np.argsort(-top_scores, axis=1)
    fused_scores = np.take_along_axis(top_scores, order, axis=1)
    fused_indices = np.take_along_axis(ind, order, axis=1)

    # --------------------- 导出结果 --------------------- #

    rows_best = []
    rows_cand = []
    rows_no = []

    for qi in range(len(new)):
        # 候选
        for rank in range(fused_indices.shape[1]):
            di = int(fused_indices[qi, rank])
            score = float(fused_scores[qi, rank])
            # 逐字段分数（对应同一 di）
            sp = float(S_payload[qi, di])
            sn = float(S_name[qi, di])
            sd = float(S_desc[qi, di])
            sc = float(S_class[qi, di])
            bonus = float(bonusM[qi, di])

            rows_cand.append({
                "q_idx": qi,
                "rank": rank + 1,
                "score_fused": round(score, 6),
                "score_payload": round(sp, 6),
                "score_name": round(sn, 6),
                "score_desc": round(sd, 6),
                "score_class": round(sc, 6),
                "bonus_class_match": round(bonus, 6),

                "alarmId": new.at[qi, "alarmId"],
                "alarmName": new.at[qi, "alarmName"],
                "alarmType": new.at[qi, "alarmType"],
                "alarmDesc": new.at[qi, "alarmDesc"],
                "payload_q": new.at[qi, "payload"],

                "ruleId": rag.at[di, "ruleId"],
                "ruleName": rag.at[di, "ruleName"],
                "ruleDescription": rag.at[di, "ruleDescription"],
                "threatClass": rag.at[di, "threatClass"],
                "payload_d": rag.at[di, "payload"],
                "verdict":    rag.at[di, "verdict"],
                "evidence":   rag.at[di, "evidence"],
                "suggestion": rag.at[di, "suggestion"],
            })

        # best
        top1_score = float(fused_scores[qi, 0])
        top1_idx = int(fused_indices[qi, 0])
        top2_score = float(
            fused_scores[qi, 1]) if fused_scores.shape[1] >= 2 else 0.0
        delta = top1_score - top2_score
        label = decide_label(top1_score, args.hi)
        # 仅 MATCH 时返回 verdict/evidence/suggestion；否则置空
        v = rag.at[top1_idx, "verdict"] if (
            "verdict" in rag.columns and label == "MATCH") else ""
        ev = rag.at[top1_idx, "evidence"] if (
            "evidence" in rag.columns and label == "MATCH") else ""
        sg = rag.at[top1_idx, "suggestion"] if (
            "suggestion" in rag.columns and label == "MATCH") else ""
        rowb = {
            "q_idx": qi,
            "decision": label,
            "score_top1": round(top1_score, 6),
            "score_top2": round(top2_score, 6),
            "delta_top1_top2": round(delta, 6),

            "alarmId": new.at[qi, "alarmId"],
            "alarmName": new.at[qi, "alarmName"],
            "alarmType": new.at[qi, "alarmType"],
            "alarmDesc": new.at[qi, "alarmDesc"],
            "payload_q": new.at[qi, "payload"],

            "ruleId": rag.at[top1_idx, "ruleId"],
            "ruleName": rag.at[top1_idx, "ruleName"],
            "ruleDescription": rag.at[top1_idx, "ruleDescription"],
            "threatClass": rag.at[top1_idx, "threatClass"],
            "payload_d": rag.at[top1_idx, "payload"],
            "verdict":    v,
            "evidence":   ev,
            "suggestion": sg,

            "score_payload": round(S_payload[qi, top1_idx], 6),
            "score_name": round(S_name[qi, top1_idx], 6),
            "score_desc": round(S_desc[qi, top1_idx], 6),
            "score_class": round(S_class[qi, top1_idx], 6),
        }
        rows_best.append(rowb)

        if label == "UNMATCH":
            rows_no.append(rowb)

    df_best = pd.DataFrame(rows_best)
    df_cand = pd.DataFrame(rows_cand)
    df_no = pd.DataFrame(rows_no)

    # summary
    summary = pd.DataFrame([
        {"key": "rag_rows", "value": len(rag)},
        {"key": "new_alert_rows", "value": len(new)},
        {"key": "topk", "value": args.topk},
        {"key": "hi_threshold", "value": args.hi},
        {"key": "rag_header_row", "value": args.rag_header_row},
        {"key": "w_payload", "value": args.w_payload},
        {"key": "w_name", "value": args.w_name},
        {"key": "w_desc", "value": args.w_desc},
        {"key": "w_class", "value": args.w_class},
        {"key": "note", "value": "TF-IDF 余弦；payload 使用 char 3-5 gram；其它字段 word 1-2 gram；包含 URL/HTML/\\xHH 解码、OOB 域名抽象；单阈值路由：score>=hi → MATCH"},
    ])

    with pd.ExcelWriter(args.out_xlsx, engine="openpyxl") as wx:
        summary.to_excel(wx, sheet_name="summary", index=False)
        df_best.to_excel(wx, sheet_name="best_match", index=False)
        df_cand.to_excel(wx, sheet_name="candidates", index=False)
        df_no.to_excel(wx, sheet_name="no_match", index=False)

        # 着色：best_match 的 decision
        wb = wx.book
        ws = wb["best_match"]
        # 找到 decision 列
        header = {ws.cell(row=1, column=j).value: j for j in range(
            1, ws.max_column + 1)}
        if "decision" in header:
            col = header["decision"]
            fill_accept = PatternFill(
                start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")  # 绿
            fill_reject = PatternFill(
                start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")  # 红
            for r in range(2, ws.max_row + 1):
                v = ws.cell(row=r, column=col).value
                if v == "MATCH":
                    ws.cell(row=r, column=col).fill = fill_accept
                elif v == "UNMATCH":
                    ws.cell(row=r, column=col).fill = fill_reject
        # 自动列宽（简易）
        for wsn in ["best_match", "candidates", "no_match"]:
            if wsn in wb.sheetnames:
                wss = wb[wsn]
                for j in range(1, wss.max_column + 1):
                    col_letter = get_column_letter(j)
                    maxlen = 10
                    for r in range(1, min(wss.max_row, 500) + 1):  # 防太慢
                        v = wss.cell(row=r, column=j).value
                        if v is None:
                            continue
                        maxlen = max(maxlen, len(str(v)) + 2)
                    wss.column_dimensions[col_letter].width = min(maxlen, 80)

    print(f"[OK] 写出匹配报告：{args.out_xlsx}")


if __name__ == "__main__":
    main()
