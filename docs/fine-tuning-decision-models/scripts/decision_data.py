"""Kiểm và chia dữ liệu fine-tune cho decision model. Chỉ dùng thư viện chuẩn.

Một bản ghi là một quyết định:
    {"group": "ticket-812", "state": "..." hoặc object JSON,
     "question": {"type": "choice" | "noul" | "score", "instructions": "...", "criteria": ...},
     "label": khoá option   hoặc   "target": {khoá option: xác suất}}

criteria: choice là {tên: mô tả}; noul là {"true": ..., "false": ...}; score là danh sách mức từ thấp
đến cao, khoá của mức là "0", "1", ... Nhãn luôn là chuỗi, kể cả noul ("true"/"false") và score ("2").
"""

import hashlib
import json
import math
from collections import Counter, defaultdict

SETS = ("train", "calibration", "dev", "test")


def options(question) -> dict[str, str]:
    """{khoá: mô tả} theo đúng thứ tự người viết câu hỏi đưa ra."""
    criteria = question["criteria"]
    if question["type"] == "score":
        return {str(i): text for i, text in enumerate(criteria)}
    return dict(criteria)


def problems(rec) -> list[str]:
    """Lỗi cấu trúc của một bản ghi; rỗng nghĩa là hợp lệ."""
    if not isinstance(rec, dict):
        return ["bản ghi không phải object"]
    out = []
    if not isinstance(rec.get("group"), str) or not rec["group"]:
        out.append("thiếu group")
    if not isinstance(rec.get("state"), (str, dict, list)) or not rec["state"]:
        out.append("state rỗng hoặc sai kiểu")
    q = rec.get("question")
    if not isinstance(q, dict) or q.get("type") not in ("choice", "noul", "score"):
        return out + ["question.type không hợp lệ"]
    if not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
        out.append("thiếu instructions")
    want = list if q["type"] == "score" else dict
    if not isinstance(q.get("criteria"), want) or len(q["criteria"]) < 2:
        return out + ["criteria sai kiểu hoặc dưới 2 option"]
    opts = options(q)
    if not all(isinstance(t, str) for t in opts.values()):
        return out + ["mô tả option phải là chuỗi"]
    if q["type"] == "noul" and set(opts) != {"true", "false"}:
        out.append("noul chỉ nhận khoá true và false")
    if ("label" in rec) == ("target" in rec):
        out.append("cần đúng một trong hai: label hoặc target")
    elif "label" in rec:
        if not isinstance(rec["label"], str) or rec["label"] not in opts:
            out.append("label không nằm trong option")
    else:
        t = rec["target"]
        if not isinstance(t, dict) or not t or not set(t) <= set(opts):
            out.append("target có khoá không nằm trong option")
        elif not all(type(p) in (int, float) and 0 <= p <= 1 for p in t.values()):
            out.append("target phải là số trong [0, 1]")
        elif not math.isclose(sum(t.values()), 1, abs_tol=1e-6):
            out.append("target không cộng thành 1")
    return out


def target(rec) -> list[float]:
    """Phân phối đích theo thứ tự option của người gọi."""
    keys = list(options(rec["question"]))
    if "target" in rec:
        return [float(rec["target"].get(k, 0.0)) for k in keys]
    return [1.0 if k == rec["label"] else 0.0 for k in keys]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def state_key(rec) -> str:
    return _digest(rec["state"])


def question_key(rec) -> str:
    """Cùng câu hỏi dù option được xếp khác thứ tự (với score thì thứ tự mức là một phần của câu hỏi)."""
    q = rec["question"]
    return _digest([q["type"], q["instructions"], q["criteria"]])


def deduplicate(records):
    """Giữ bản đầu của mỗi (state, câu hỏi). Hai đáp án khác nhau cho cùng đầu vào là conflict: bỏ cả
    hai và trả về để người xem lại. Trả (bản ghi giữ lại, số bản trùng, danh sách nhóm conflict)."""
    by_input = defaultdict(list)
    for rec in records:
        by_input[state_key(rec), question_key(rec)].append(rec)
    kept, duplicates, conflicts = [], 0, []
    for rows in by_input.values():
        answers = {_digest(sorted(zip(options(r["question"]), target(r)))) for r in rows}
        if len(answers) > 1:
            conflicts.append(rows)
        else:
            kept.append(rows[0])
            duplicates += len(rows) - 1
    return kept, duplicates, conflicts


def audit(records) -> dict:
    """Những con số cần đọc trước khi train. Chỉ báo cáo, không tự quyết định đạt hay không đạt."""
    records = list(records)
    by_question, questions_per_state = defaultdict(list), defaultdict(set)
    for rec in records:
        by_question[question_key(rec)].append(rec)
        questions_per_state[state_key(rec)].add(question_key(rec))
    report = {}
    for key, rows in by_question.items():
        opts = list(options(rows[0]["question"]))
        hard = [r for r in rows if max(target(r)) == 1.0]
        counts = Counter(opts[target(r).index(1.0)] if list(options(r["question"])) == opts
                         else list(options(r["question"]))[target(r).index(1.0)] for r in hard)
        report[key] = {
            "instructions": rows[0]["question"]["instructions"],
            "n": len(rows), "soft": len(rows) - len(hard),
            "share": {k: counts[k] / len(hard) if hard else None for k in opts},
            "majority": max(counts.values()) / len(hard) if hard else None,
        }
    # Đáp án đúng có hay là option có mô tả dài nhất không? So với tỉ lệ nếu chọn ngẫu nhiên.
    longest = expected = n = 0
    for rec in records:
        texts, t = list(options(rec["question"]).values()), target(rec)
        if max(t) < 1.0:
            continue
        top = max(map(len, texts))
        ties = [i for i, x in enumerate(texts) if len(x) == top]
        longest += t.index(1.0) in ties
        expected += len(ties) / len(texts)
        n += 1
    return {
        "questions": report,
        "single_question_states": sum(len(q) == 1 for q in questions_per_state.values()) / len(questions_per_state)
        if questions_per_state else None,
        "longest_is_right": longest / n if n else None,
        "longest_by_chance": expected / n if n else None,
    }


def link_groups(records) -> list[dict]:
    """Bản sao của các bản ghi, với group là tên chung của cả cụm: hai bản ghi chung group hoặc chung state
    thuộc một cụm, kể cả nối bắc cầu. Gọi TRƯỚC deduplicate: bản trùng bị bỏ có thể là cầu nối duy nhất
    giữa hai nhóm."""
    records, parent = list(records), {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for rec in records:
        a, b = find("g:" + rec["group"]), find("s:" + state_key(rec))
        parent[max(a, b)] = min(a, b)       # gốc là tên nhóm nhỏ nhất, không phụ thuộc thứ tự bản ghi
    return [{**rec, "group": find("g:" + rec["group"])[2:]} for rec in records]


def split(records, calibration=0.15, dev=0.15, test=0.15) -> dict[str, list]:
    """Chia theo cụm của link_groups. Tỉ lệ tính trên số cụm nên số bản ghi chỉ xấp xỉ; ít cụm thì có tập
    rỗng, hãy xem số cụm của từng tập trước khi dùng."""
    if not all(0 <= x < 1 for x in (calibration, dev, test)) or calibration + dev + test >= 1:
        raise ValueError("tỉ lệ phải nằm trong [0, 1) và tổng ba tập nhỏ hơn 1")
    out = {name: [] for name in SETS}
    for rec in link_groups(records):
        u = int(_digest(rec["group"])[:12], 16) / 16**12
        name = ("test" if u < test else "dev" if u < test + dev
                else "calibration" if u < test + dev + calibration else "train")
        out[name].append(rec)
    return out
