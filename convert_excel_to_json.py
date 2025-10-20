"""
读取 test_RAG.xlsx（第二行作表头）→ 按映射输出 test_RAG_converted.json
用法示例：
  python convert_excel_to_json.py
  python convert_excel_to_json.py -i /path/to/test_RAG.xlsx -o /path/to/test_RAG_converted.json --header-row 1
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Any, Optional, Union

import pandas as pd


# 输出字段映射：("col","列名") 来自表格列；("const", 值) 固定常量
MAPPING: Dict[str, Tuple[str, Any]] = {
    "alarmId":               ("col",   "uuId"),
    "alarmEngine":           ("col",   "engine"),
    "alarmCompany":          ("const", "国家能源集团"),
    "alarmArea":             ("const", "北京市"),
    "alarmName":             ("col",   "ruleName"),
    "alarmType":             ("col",   "eventType"),
    "alarmDesc":             ("col",   "ruleDescription"),
    "alarmLevel":            ("col",   "riskLevel"),
    "ruleId":                ("col",   "reqRuleId"),
    "ruleName":              ("col",   "ruleName"),
    "ruleDesc":              ("col",   "ruleDescription"),
    "alarmTime":             ("col",   "recordTimestamp"),
    "transportProtocol":     ("col",   "l4Protocol"),
    "applicationProtocol":   ("col",   "l7Protocol"),
    "srcIp":                 ("col",   "srcIp"),
    "srcPort":               ("col",   "srcPort"),
    "dstIp":                 ("col",   "dstIp"),
    "dstPort":               ("col",   "dstPort"),
    "payload":               ("col",   "payload"),
    "dataRaw":               ("col",   "rawMsg"),
}


def _maybe_int_port(v):
    """尽量把端口转为 int（Excel 可能读取为 float 或 str），失败则原样返回。"""
    if v is None:
        return None
    try:
        return int(float(v))
    except Exception:
        return v


def convert_excel_to_json(
    in_path: Path,
    out_path: Path,
    header_row: int = 1,
    sheet: Optional[Union[int, str]] = None,
) -> None:
    """
    将 Excel 转为 JSON 数组文件。
    :param in_path:  输入 Excel 路径
    :param out_path: 输出 JSON 路径
    :param header_row: 表头所在的“0 起始行号”；例如第二行作为表头 -> 1
    :param sheet:  工作表名或索引；None 表示默认第一张表
    """
    # 读取 Excel：第二行作表头（header=1）
    if sheet is None:
        df = pd.read_excel(in_path, header=header_row)
    else:
        df = pd.read_excel(in_path, header=header_row, sheet_name=sheet)

    # 统一缺失为 None，便于 JSON 序列化
    df = df.where(pd.notna(df), None)

    missing_cols = set()
    out_rows = []

    for _, row in df.iterrows():
        obj: Dict[str, Any] = {}
        for out_key, (kind, val) in MAPPING.items():
            if kind == "const":
                obj[out_key] = val
            elif kind == "col":
                if val not in df.columns:
                    missing_cols.add(val)
                    obj[out_key] = None
                else:
                    v = row[val]
                    # 时间戳统一为 ISO 字符串
                    if isinstance(v, pd.Timestamp):
                        v = v.isoformat()
                    # 尝试把端口转为 int
                    if out_key in ("srcPort", "dstPort"):
                        v = _maybe_int_port(v)
                    obj[out_key] = v
            else:
                obj[out_key] = None
        out_rows.append(obj)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)

    print(f"OK: {in_path} → {out_path}, 共 {len(out_rows)} 条")
    if missing_cols:
        print("注意：以下列未在表格中找到，已用 None 填充：", ", ".join(sorted(missing_cols)))


def main():
    parser = argparse.ArgumentParser(
        description="Convert RAG Excel to JSON with second-row header mapping.")
    parser.add_argument("-i", "--input", type=Path, default=Path("test_RAG.xlsx"),
                        help="输入 Excel 路径（默认：test_RAG.xlsx）")
    parser.add_argument("-o", "--output", type=Path, default=Path("test_RAG_converted.json"),
                        help="输出 JSON 路径（默认：test_RAG_converted.json）")
    parser.add_argument("--header-row", type=int, default=1,
                        help="表头行号（0 起始）；第二行作表头请用 1（默认：1）")
    parser.add_argument("--sheet", type=str, default=None,
                        help="工作表名（或用整数索引传入）；默认 None=第一张表")
    args = parser.parse_args()

    sheet: Optional[Union[int, str]]
    if args.sheet is None:
        sheet = None
    else:
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet  # 字符串表名

    convert_excel_to_json(
        in_path=args.input,
        out_path=args.output,
        header_row=args.header_row,
        sheet=sheet,
    )


if __name__ == "__main__":
    main()
