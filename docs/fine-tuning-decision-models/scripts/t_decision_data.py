import copy
import random
from decision_data import SETS, audit, deduplicate, link_groups, problems, question_key, split, target

TEAM = {"type": "choice", "instructions": "Đội nào xử lý?",
        "criteria": {"billing": "Thanh toán", "tech": "Lỗi kỹ thuật", "none": "Không đội nào phù hợp"}}
REFUND = {"type": "noul", "instructions": "Khách có đòi hoàn tiền không?", "criteria": {"true": "Có", "false": "Không"}}
URGENT = {"type": "score", "instructions": "Gấp cỡ nào?", "criteria": ["Chờ được", "Trong ngày", "Ngay"]}


def rec(state="Bị trừ tiền hai lần", q=TEAM, group="t1", **ans):
    return {"group": group, "state": state, "question": q, **(ans or {"label": "billing"})}


# hợp lệ ở cả ba loại; target theo thứ tự option
assert problems(rec()) == [] and target(rec()) == [1, 0, 0]
assert problems(rec(q=REFUND, label="false")) == [] and target(rec(q=REFUND, label="false")) == [0, 1]
assert problems(rec(q=URGENT, target={"1": 0.4, "2": 0.6})) == []
assert target(rec(q=URGENT, target={"1": 0.4, "2": 0.6})) == [0, 0.4, 0.6]
assert problems(rec(state={"tiêu đề": "x"})) == []

# lỗi cấu trúc
assert "label không nằm trong option" in problems(rec(label="Billing"))
assert "label không nằm trong option" in problems(rec(q=REFUND, label=True))
assert "target không cộng thành 1" in problems(rec(target={"billing": 0.5}))
assert "target phải là số trong [0, 1]" in problems(rec(target={"billing": True}))
assert "cần đúng một trong hai: label hoặc target" in problems(rec(label="billing", target={"billing": 1.0}))
assert "noul chỉ nhận khoá true và false" in problems(
    rec(q={**REFUND, "criteria": {"yes": "", "no": ""}}, label="yes"))
assert "thiếu group" in problems({**rec(), "group": ""})
assert problems(None) and problems({}) and problems(rec(q={**TEAM, "criteria": ["a", "b"]}))

# đổi thứ tự option: vẫn cùng câu hỏi, cùng đáp án
flipped = copy.deepcopy(TEAM)
flipped["criteria"] = dict(reversed(TEAM["criteria"].items()))
assert question_key(rec()) == question_key(rec(q=flipped))
kept, dup, conflicts = deduplicate([rec(), rec(q=flipped), rec(state="App văng", label="tech")])
assert (len(kept), dup, conflicts) == (2, 1, [])
# đáp án trái nhau cho cùng đầu vào: bỏ cả hai
kept, dup, conflicts = deduplicate([rec(), rec(label="tech")])
assert kept == [] and dup == 0 and len(conflicts[0]) == 2

# audit
a = audit([rec(), rec("App văng", label="tech"), rec("Hoá đơn sai", q=flipped), rec("Khó nói", target={"billing": .5, "tech": .5}),
           rec("App văng", q=REFUND, label="false")])
team = a["questions"][question_key(rec())]
assert team["n"] == 4 and team["soft"] == 1 and team["share"] == {"billing": 2 / 3, "tech": 1 / 3, "none": 0}
assert team["majority"] == 2 / 3 and a["single_question_states"] == 3 / 4
assert audit([rec(label="none")])["longest_is_right"] == 1 and audit([rec(label="none")])["longest_by_chance"] == 1 / 3

# chia: không cụm nào nằm ở hai tập, kể cả nối bắc cầu qua state chung
rows = [rec(f"state {i}", group=f"g{i // 3}") for i in range(3000)]
rows += [rec("state 0", group="g500", q=REFUND, label="true")]      # nối g0 với g500
parts = split(rows)
where = {}
for name in SETS:
    for r in parts[name]:
        assert where.setdefault(int(r["state"].split()[1]) // 3, name) == name      # nhóm gốc
assert {r["group"] for r in link_groups(rows) if r["state"] in ("state 0", "state 1500")} == {"g0"}
assert where[0] == where[500] and sum(map(len, parts.values())) == 3001
assert all(0.11 < len(parts[n]) / 3001 < 0.19 for n in SETS[1:]), {k: len(v) for k, v in parts.items()}
# không phụ thuộc thứ tự bản ghi
shuffled = rows[:]
random.Random(1).shuffle(shuffled)
again = split(shuffled)
assert all({(r["group"], str(r["state"])) for r in parts[n]} == {(r["group"], str(r["state"])) for r in again[n]} for n in SETS)
# lọc trùng trước khi chia: bản trùng bị bỏ là cầu nối g1-g3, cụm vẫn phải đi cùng nhau ở mọi thứ tự
for i in range(60):
    bridge = [rec("A", group="g1"), rec("A", group=f"h{i}"), rec("B", group="g1"), rec("C", group=f"h{i}")]
    for rows_ in (bridge, bridge[::-1]):
        kept, dup, _ = deduplicate(link_groups(rows_))
        assert dup == 1 and sum(bool(v) for v in split(kept).values()) == 1
# iterator dùng một lần không làm mất dữ liệu
assert sum(map(len, split(iter(rows)).values())) == 3001
assert audit(iter([rec()])) == audit([rec()])
# tỉ lệ sai đơn vị bị từ chối; tập đặt 0 thì rỗng
for bad in ({"test": 15}, {"dev": -0.1}, {"test": 0.5, "dev": 0.5}, {"test": float("nan")}):
    try:
        split([rec()], **bad)
    except ValueError:
        continue
    raise AssertionError(bad)
assert split(rows, calibration=0)["calibration"] == []
print("ok decision_data")
