from rag_alarm_match import (
    normalize_text, _abstract_oob_domains, infer_col,
    load_rag_xlsx, load_new_alerts, build_vectorizers,
    cosine_topk, fuse_scores, make_bonus_matrix, decide_label, main
)
import json
import os
import sys
import io
import pandas as pd
import numpy as np
import openpyxl
import pytest

# 让测试能 import 到同目录下的 rag_alarm_match.py
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))


# -----------------------------
# 辅助：构造最小样本 rag.xlsx / 新告警.json
# -----------------------------


def make_sample_rag_xlsx(tmp_path, header_row_is_second=True):
    """构造一个含两条规则的最小 rag.xlsx：
       rule1: SQLi 命中样本，含 verdict/evidence/suggestion
       rule2: XSS 非命中样本
    """
    df = pd.DataFrame([
        {
            "ruleId": "r1",
            "ruleName": "SQL Injection - UNION",
            "ruleDescription": "Detects UNION SELECT in query string",
            "threatClass": "sqli",
            "payload": "id=1 UNION SELECT username,password FROM users",
            "verdict": "恶意",
            "evidence": "请求串中包含 'UNION SELECT' 及表名关键字",
            "suggestion": "拦截请求；对入参做参数化与 WAF 规则优化"
        },
        {
            "ruleId": "r2",
            "ruleName": "Reflected XSS",
            "ruleDescription": "Detects <script>alert(1)</script>",
            "threatClass": "xss",
            "payload": "<script>alert(1)</script>",
            "verdict": "恶意",
            "evidence": "脚本标签注入",
            "suggestion": "对输出做 HTML 转义与 CSP"
        },
    ])

    xlsx_path = tmp_path / "rag.xlsx"
    if header_row_is_second:
        # 把真正表头写在第 2 行（startrow=1），第 1 行写一行占位
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as wx:
            # 先写一行“假表头”，模拟你的真实文件情况
            pd.DataFrame([["dummy"] * len(df.columns)]
                         ).to_excel(wx, index=False, header=False)
            # 再从第二行写真实表
            df.to_excel(wx, index=False, startrow=1)
    else:
        df.to_excel(xlsx_path, index=False)

    return xlsx_path


def make_sample_alerts_json(tmp_path, ndjson=False):
    """构造两条新告警：
       q1: 与 SQLi 规则相似（应 MATCH）
       q2: 与任何规则相似度很低（应 UNMATCH）
    """
    alerts = [
        {
            "alarmId": "a1",
            "alarmName": "Possible SQLi",
            "alarmType": "sqli",
            "alarmDesc": "union based injection trial",
            "payload": "page?id=2%20UNION%20SELECT%20name%2Cpass%20FROM%20users"
        },
        {
            "alarmId": "a2",
            "alarmName": "Benign ping",
            "alarmType": "healthcheck",
            "alarmDesc": "ok",
            "payload": "GET /health HTTP/1.1"
        }
    ]
    path = tmp_path / ("新告警.json")
    if ndjson:
        with open(path, "w", encoding="utf-8") as f:
            for row in alerts:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(alerts, f, ensure_ascii=False, indent=2)
    return path


# -----------------------------
# 单元测试：纯函数
# -----------------------------

def test_normalize_text_and_oob():
    s = "http%3a%2f%2fA1.B2.cdn.EVIL.com/path?x=%5Cx3d"
    out = normalize_text(s)
    # URL/HTML 解码 + 小写
    assert "http://" in out and "evil.com" in out
    # \xHH 还原
    assert "=" in out
    # OOB 域名抽象：随机子域折叠为 <rand_sub>.evil.com
    assert "<rand_sub>.evil.com" in out


def test_abstract_oob_domains_only_domains():
    t = _abstract_oob_domains("a.b.example.co.uk and 1.2.3.4")
    assert "<rand_sub>.example.co.uk" in t
    # IP 不应被误替换
    assert "1.2.3.4" in t


def test_infer_col_various_headers():
    df = pd.DataFrame(
        columns=["Rule Name", "rule_description", "THREATCLASS", "PAYLOAD"])
    assert infer_col(df, ["ruleName"]) == "Rule Name"
    assert infer_col(df, ["ruleDescription"]) == "rule_description"
    assert infer_col(df, ["threatClass"]) == "THREATCLASS"
    assert infer_col(df, ["payload"]) == "PAYLOAD"


def test_cosine_topk_shapes_edgecases():
    # nq==1 / nd==3；确保不会触发 axis 错
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="word")
    corpus = ["a b", "a c", "x y"]
    D = vec.fit_transform(corpus)     # (3, V)
    Q = vec.transform(["a b"])        # (1, V)
    scores, idx = cosine_topk(Q, D, topk=2)
    assert scores.shape == (1, 2) and idx.shape == (1, 2)
    assert scores[0, 0] >= scores[0, 1]


def test_fuse_scores_weight_normalization():
    ws = {"payload": 0.4, "name": 0.2, "desc": 0.2, "class": 0.2}
    s = np.ones((2, 3))
    bonus = np.zeros((2, 3))
    S = fuse_scores(ws, s, s, s, s, bonus)
    # 四个 1 的加权和 = 1.0
    assert np.allclose(S, 1.0)


def test_make_bonus_matrix():
    q = ["SQLi", "dns"]
    d = ["sqli", "xss"]
    M = make_bonus_matrix(q, d, bonus=0.02)
    # 规范化后 "sqli"== "sqli" 命中一次
    assert M.shape == (2, 2) and np.isclose(
        M[0, 0], 0.02) and np.isclose(M.sum(), 0.02)


def test_decide_label_binary():
    assert decide_label(0.9, 0.85) == "MATCH"
    assert decide_label(0.5, 0.85) == "UNMATCH"


# -----------------------------
# I/O 层：load_rag_xlsx / load_new_alerts
# -----------------------------

def test_load_rag_with_header_row(tmp_path):
    rag_path = make_sample_rag_xlsx(tmp_path, header_row_is_second=True)
    rag = load_rag_xlsx(str(rag_path), header_row=1)
    assert {"ruleName", "ruleDescription", "threatClass", "payload",
            "verdict", "evidence", "suggestion"}.issubset(set(rag.columns))
    # 规范化字段应存在且非空
    assert rag["_norm_payload"].str.len().gt(0).all()


def test_load_new_alerts_json_and_ndjson(tmp_path):
    # 数组 JSON
    p1 = make_sample_alerts_json(tmp_path, ndjson=False)
    new1 = load_new_alerts(str(p1))
    assert {"alarmName", "alarmType", "alarmDesc",
            "payload"}.issubset(set(new1.columns))
    # NDJSON
    p2 = make_sample_alerts_json(tmp_path, ndjson=True)
    new2 = load_new_alerts(str(p2))
    assert len(new2) == len(new1)


# -----------------------------
# 端到端：跑 main() 生成 Excel 并校验业务规则
# -----------------------------

def test_end_to_end_match_and_unmatch(tmp_path, monkeypatch):
    rag_path = make_sample_rag_xlsx(tmp_path, header_row_is_second=True)
    alert_path = make_sample_alerts_json(tmp_path, ndjson=False)
    out_path = tmp_path / "匹配报告.xlsx"

    # 调低阈值以确保第一条是 MATCH（稳妥）
    argv = [
        "rag_alarm_match.py",
        "--rag-xlsx", str(rag_path),
        "--new-json", str(alert_path),
        "--out-xlsx", str(out_path),
        "--rag-header-row", "1",
        "--hi", "0.75",
        "--topk", "2",
        "--w-payload", "0.40", "--w-name", "0.20", "--w-desc", "0.20", "--w-class", "0.20"
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()

    assert out_path.exists(), "未生成匹配报告.xlsx"

    # 读回 4 个表
    xl = pd.ExcelFile(out_path)
    best = xl.parse("best_match")
    cand = xl.parse("candidates")
    no = xl.parse("no_match")
    summary = xl.parse("summary")

    # 1) candidates 行数 = new_alert_rows * min(topk, rag_rows)
    new_rows = int(summary.loc[summary["key"] ==
                   "new_alert_rows", "value"].iloc[0])
    rag_rows = int(summary.loc[summary["key"] == "rag_rows", "value"].iloc[0])
    topk = int(summary.loc[summary["key"] == "topk", "value"].iloc[0])
    assert len(cand) == new_rows * min(topk, rag_rows)

    # 2) 两条告警：第一条应 MATCH 且回填三列，第二条 UNMATCH 且三列为空
    assert set(best["decision"].unique()).issubset({"MATCH", "UNMATCH"})
    # 找到 a1 / a2 各自的行
    row_a1 = best[best["alarmId"] == "a1"].iloc[0]
    row_a2 = best[best["alarmId"] == "a2"].iloc[0]
    assert row_a1["decision"] == "MATCH"
    assert (row_a1["verdict"] != "") and (
        row_a1["evidence"] != "") and (row_a1["suggestion"] != "")
    assert row_a2["decision"] == "UNMATCH"
    assert (row_a2["verdict"] == "") and (
        row_a2["evidence"] == "") and (row_a2["suggestion"] == "")

    # 3) no_match 表只包含 UNMATCH 的告警（这里应只有 a2）
    assert set(no["decision"].unique()).issubset({"UNMATCH"}) or len(no) == 0
    if len(no) > 0:
        assert all(no["verdict"].fillna("") == "") and all(
            no["evidence"].fillna("") == "") and all(no["suggestion"].fillna("") == "")

    # 4) summary 里的 note 应包含“单阈值路由”提示
    assert any(summary["value"].astype(
        str).str.contains("单阈值路由").fillna(False))
