"""Sinh link-before-dedup.svg: lọc trùng trước hay nối nhóm trước (§2.7).

Kết quả chia lấy từ scripts/decision_data.py, không vẽ tay. Hai khách cùng gửi văn bản A; khách 1 còn gửi B,
khách 2 còn gửi C. Tên hai khách được dò để thấy trường hợp rò rỉ train/test khi lọc trùng trước.
Hai màu có nghĩa: train xanh dương, test cam. Hình tĩnh: so hai cách làm, không có diễn biến theo thời gian.

Chạy: python3 make_link_before_dedup.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "assets"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import svgkit  # noqa: E402
from decision_data import deduplicate, link_groups, split  # noqa: E402

Q = {"type": "noul", "instructions": "Có đòi hoàn tiền không?", "criteria": {"true": "Có", "false": "Không"}}


def placed(records):
    return {r["state"]: name for name, rows in split(records).items() for r in rows}


for i in range(1000):
    rows = [{"group": g, "state": s, "question": Q, "label": "true"}
            for g, s in ((f"k1-{i}", "A"), (f"k1-{i}", "B"), (f"k2-{i}", "A"), (f"k2-{i}", "C"))]
    wrong, right = placed(deduplicate(rows)[0]), placed(deduplicate(link_groups(rows))[0])
    if wrong == {"A": "train", "B": "train", "C": "test"}:
        break
else:
    raise AssertionError("không tìm được ví dụ rò rỉ")
assert right == {"A": "train", "B": "train", "C": "train"}, right

W, H = 880, 430
BLUE = {"train": "blue", "test": "orange"}
body = ['<text class="title" x="24" y="38">Nối nhóm trước, lọc trùng sau</text>',
        '<text class="cap2" x="24" y="62">Hai khách cùng gửi văn bản A. Bản A thứ hai là cầu nối duy nhất cho biết hai nhóm liên quan nhau.</text>',
        svgkit.legend(24, 92, [("blue", "vào train"), ("orange", "vào test"), ("slot", "bản trùng bị bỏ")])]


def panel(x0, title, result, linked, lines):
    body.append(f'<text class="row" x="{x0}" y="132">{title}</text>')
    if linked:
        body.append(f'<rect class="lfg" x="{x0 - 10}" y="146" width="396" height="182" rx="10"/>')
    for k, (who, other) in enumerate((("Khách 1", "B"), ("Khách 2", "C"))):
        y = 162 + k * 88
        body.append(f'<text class="cap" x="{x0 + 4}" y="{y + 36}">{who}</text>')
        body.append(svgkit.box(x0 + 90, y, 120, 60, BLUE[result["A"]] if k == 0 else "slot", "A"))
        body.append(svgkit.box(x0 + 240, y, 120, 60, BLUE[result[other]], other))
    if linked:
        body.append(f'<line class="lfg" x1="{x0 + 150}" y1="222" x2="{x0 + 150}" y2="250"/>'
                    f'<text class="sub" x="{x0 + 160}" y="240">cùng văn bản</text>')
    for k, line in enumerate(lines):
        body.append(f'<text class="{"cap" if k == 0 else "cap2"}" x="{x0}" y="{360 + 22 * k}">{line}</text>')


panel(34, "Lọc trùng trước", wrong, False,
      ["C rơi vào test, tách khỏi A và B.", "Mất cầu nối nên hai khách bị coi là không liên quan:", "điểm test bị rò rỉ."])
panel(464, "Nối nhóm trước", right, True,
      ["Cả cụm vào cùng một tập.", "Bản A thừa vẫn bị bỏ, nhưng quan hệ giữa", "hai khách đã được ghi lại."])

svgkit.write(__file__, "link-before-dedup.svg", svgkit.svg(
    W, H, "Hai khách cùng gửi văn bản A. Lọc trùng trước làm mất cầu nối, văn bản C của khách 2 rơi vào test trong khi "
    "A và B ở train. Nối nhóm trước thì cả cụm A, B, C vào cùng một tập", body))
