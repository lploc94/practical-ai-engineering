"""Sinh data-roles.svg: SVG tĩnh, mỗi tập dữ liệu được phép quyết định việc gì (§2.7).

Hình tĩnh vì đây là quan hệ tập dữ liệu -> quyết định. Hai màu có nghĩa: xanh dương là dữ liệu có sẵn,
cam là việc đang làm. Tập test vẽ viền trung tính vì không được dùng cho quyết định nào trong vòng lặp.

Chạy: python3 make_data_roles.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "assets"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import svgkit  # noqa: E402
from decision_data import SETS  # noqa: E402

ROWS = [
    ("train", "Cập nhật weights", "Chỉ tập này được augment và thêm dữ liệu tổng hợp"),
    ("calibration", "Fit temperature", "Giống production, không trùng nhóm với train"),
    ("dev", "Chọn recipe, checkpoint, ngưỡng", "Đọc nhiều lần nên điểm sẽ dần lạc quan"),
    ("test", "Kết luận ship hay không", "Đọc một lần cho mỗi ứng viên, sau khi đã chốt mọi thứ"),
]
assert tuple(r[0] for r in ROWS) == SETS

W, H = 860, 396
body = ['<text class="title" x="24" y="38">Mỗi tập dữ liệu chỉ quyết định một việc</text>',
        '<text class="cap2" x="24" y="62">Chia theo nhóm trước, augment sau. Dùng một tập cho hai việc thì con số ở việc sau hết giá trị.</text>']
for i, (name, job, note) in enumerate(ROWS):
    y = 88 + i * 74
    body.append(svgkit.box(24, y, 150, 50, "tok" if name == "test" else "blue", name))
    body.append(f'<line class="lmuted" x1="180" y1="{y + 25}" x2="232" y2="{y + 25}" marker-end="url(#afg)"/>')
    body.append(f'<rect class="{"tok" if name == "test" else "orange"}" x="240" y="{y}" width="250" height="50" rx="7"/>'
                f'<text class="cap mid" x="365" y="{y + 30}">{job}</text>')
    body.append(f'<text class="cap2" x="508" y="{y + 30}">{note}</text>')

svgkit.write(__file__, "data-roles.svg", svgkit.svg(
    W, H, "Bốn tập dữ liệu và việc mỗi tập quyết định: train cập nhật weights, calibration fit temperature, "
    "dev chọn recipe, checkpoint và ngưỡng, test chỉ dùng để kết luận ship hay không", body))
