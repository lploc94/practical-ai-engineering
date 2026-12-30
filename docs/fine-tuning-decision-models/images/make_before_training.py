"""Sinh before-training.svg: sáu việc nên thử, từ rẻ đến đắt (§1.2).

Bậc thang chỉ thể hiện THỨ TỰ, chiều cao không phải số đo chi phí. Xanh dương: chưa phải train. Cam: train.
Script kiểm sáu bước khớp thứ tự danh sách trong README. Hình tĩnh vì đây là một thứ tự cố định.

Chạy: python3 make_before_training.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "assets"))
import svgkit  # noqa: E402

# (đầu mục in đậm trong README, hai dòng trên hình, dùng khi)
STEPS = [
    ("Viết lại câu hỏi và mô tả option.", ("Viết lại câu hỏi", "và mô tả option"), ("Option dễ", "nhầm lẫn")),
    ("Đưa phép tính ra khỏi model.", ("Đưa phép tính", "ra code"), ("Ngày tháng,", "số học")),
    ("Thêm hoặc tách câu hỏi.", ("Thêm hoặc", "tách câu hỏi"), ("Quy ước riêng", "của công ty")),
    ("Calibrate lại.", ("Calibrate lại", ""), ("Đáp án đúng,", "xác suất lệch")),
    ("Đổi sang base tốt hơn.", ("Đổi sang", "base tốt hơn"), ("Model nhỏ", "không đủ sức")),
    ("Fine-tune.", ("Fine-tune", ""), ("Năm bước trên", "không đủ")),
]
text = (HERE.parent / "README.md").read_text(encoding="utf-8")
for n, (head, _, _) in enumerate(STEPS, 1):
    assert f"\n{n}. **{head}**" in text, f"§1.2 không có bước {n}: {head}"

W, H, BW, RISE, BASE = 900, 400, 136, 30, 318
body = ['<text class="title" x="24" y="38">Thử gì trước khi train</text>',
        '<text class="cap2" x="24" y="62">Đi từ trái sang phải, dừng ở bước đầu tiên đạt yêu cầu. Bậc thang chỉ thứ tự, không phải số đo chi phí.</text>',
        svgkit.legend(24, 92, [("blue", "không train"), ("orange", "train")])]
for i, (_, (a, b), (c, d)) in enumerate(STEPS):
    x, y = 24 + i * (BW + 7), BASE - 56 - i * RISE
    cx = x + BW / 2
    body.append(f'<rect class="{"orange" if i == 5 else "blue"}" x="{x}" y="{y}" width="{BW}" height="{BASE - y}" rx="7"/>'
                f'<text class="cap mid" x="{cx}" y="{y + (24 if b else 33)}">{i + 1}. {a}</text>')
    if b:
        body.append(f'<text class="cap mid" x="{cx}" y="{y + 43}">{b}</text>')
    body.append(f'<text class="cap2 mid" x="{cx}" y="{BASE + 26}">{c}</text><text class="cap2 mid" x="{cx}" y="{BASE + 44}">{d}</text>')
body.append(f'<text class="sub" x="24" y="{H - 12}">Dòng dưới mỗi bậc: khi nào bước đó giúp được.</text>')

svgkit.write(__file__, "before-training.svg", svgkit.svg(
    W, H, "Sáu việc theo thứ tự nên thử: viết lại câu hỏi, đưa phép tính ra code, thêm hoặc tách câu hỏi, calibrate lại, "
    "đổi sang base tốt hơn, và cuối cùng mới fine-tune", body))
