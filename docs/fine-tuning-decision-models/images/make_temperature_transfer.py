"""Sinh temperature-transfer.svg: temperature fit trên tập dễ áp vào production khó hơn (§3.1).

DỮ LIỆU MÔ PHỎNG, không phải đo trên model thật. Mỗi câu có 4 option, z ~ N(0, 1.5), nhãn rút từ softmax(z).
Model báo logits z * scale. Tập giống train: scale 1.25 (hơi quá tự tin). Production: scale 2.6 (quá tự tin nặng
vì câu lạ). Fit T bằng scripts/calibration.py trên từng tập, rồi vẽ độ tự tin so với tỉ lệ đúng TRÊN PRODUCTION.
Hình tĩnh: hai trạng thái để so, không có diễn biến theo thời gian.

Chạy: python3 make_temperature_transfer.py
"""

import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "assets"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import svgkit  # noqa: E402
from calibration import ece, fit_temperature, judged, softmax  # noqa: E402


def simulate(n, scale, seed):
    rng, rows = random.Random(seed), []
    for _ in range(n):
        z = [rng.gauss(0, 1.5) for _ in range(4)]
        y = rng.choices(range(4), softmax(z))[0]
        rows.append(([x * scale for x in z], [float(i == y) for i in range(4)]))
    return rows


easy, prod_fit, prod_eval = simulate(4000, 1.25, 11), simulate(4000, 2.6, 12), simulate(20000, 2.6, 13)
t_easy, t_prod = fit_temperature(easy)[0], fit_temperature(prod_fit)[0]
wrong, right = judged(prod_eval, t_easy), judged(prod_eval, t_prod)
e_wrong, e_right = ece(wrong), ece(right)
# Hai dòng của bảng ở §3.1: mỗi số gắn với đúng tập của nó
SHOWN = (f"{t_easy:.2f}", f"{t_prod:.2f}", f"{e_wrong:.3f}", f"{e_right:.3f}")
README = (HERE.parent / "README.md").read_text(encoding="utf-8").splitlines()
for line in (f"| Giống train | {SHOWN[0]} | {SHOWN[2]} |", f"| Giống production | {SHOWN[1]} | {SHOWN[3]} |"):
    assert line in README, f"bảng ở §3.1 phải có dòng: {line}"


def curve(pairs):
    bins: dict[int, list] = {}
    for p, ok in pairs:
        bins.setdefault(min(int(p * 10), 9), []).append((p, ok))
    return [(sum(p for p, _ in g) / len(g), sum(ok for _, ok in g) / len(g)) for _, g in sorted(bins.items()) if len(g) >= 100]


W, H, X0, Y0, S = 860, 470, 80, 404, 300
X = lambda p: X0 + (p - 0.2) / 0.8 * S * 1.35
Y = lambda a: Y0 - (a - 0.2) / 0.8 * S
body = ['<text class="title" x="24" y="38">Temperature fit sai chỗ thì production vẫn quá tự tin</text>',
        '<text class="cap2" x="24" y="62">Dữ liệu mô phỏng. Cả hai đường đo trên production, chỉ khác tập dùng để fit T.</text>']
for v in (0.2, 0.4, 0.6, 0.8, 1.0):
    body.append(f'<line class="grid" x1="{X0}" y1="{Y(v):.1f}" x2="{X(1):.1f}" y2="{Y(v):.1f}"/>'
                f'<text class="sub end" x="{X0 - 8}" y="{Y(v) + 4:.1f}">{v:.0%}</text>'
                f'<text class="sub mid" x="{X(v):.1f}" y="{Y0 + 20}">{v:.0%}</text>')
body.append(f'<line class="lmuted dash" x1="{X(.2):.1f}" y1="{Y(.2):.1f}" x2="{X(1):.1f}" y2="{Y(1):.1f}"/>')
for pairs, color in ((right, "blue"), (wrong, "orange")):
    pts = [(X(p), Y(a)) for p, a in curve(pairs)]
    body.append(f'<polyline class="l{color}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
    body += [f'<circle class="f{color}" cx="{x:.1f}" cy="{y:.1f}" r="4"/>' for x, y in pts]
body.append(f'<text class="sub" x="{X0}" y="{Y(1) - 12:.1f}">Tỉ lệ đúng thật</text>')
body.append(f'<text class="sub end" x="{X(1):.1f}" y="{Y0 + 42}">Xác suất model báo cho đáp án được chọn</text>')
for y, color, head, l1, l2 in (
        (150, "blue", "Fit trên dữ liệu giống production", f"T = {SHOWN[1]}, ECE {SHOWN[3]}", "Nằm sát đường chéo"),
        (250, "orange", "Fit trên dữ liệu giống train", f"T = {SHOWN[0]}, ECE {SHOWN[2]}", "Báo cao hơn tỉ lệ đúng")):
    body.append(f'<rect class="f{color}" x="540" y="{y - 12}" width="14" height="14" rx="3"/><text class="row" x="562" y="{y}">{head}</text>'
                f'<text class="cap" x="562" y="{y + 24}">{l1}</text><text class="cap2" x="562" y="{y + 45}">{l2}</text>')
body.append('<line class="lmuted dash" x1="540" y1="346" x2="554" y2="346"/><text class="cap2" x="562" y="350">Đường chéo: báo bao nhiêu đúng bấy nhiêu</text>')

svgkit.write(__file__, "temperature-transfer.svg", svgkit.svg(
    W, H, f"Dữ liệu mô phỏng: temperature {SHOWN[0]} fit trên tập giống train để lại ECE {SHOWN[2]} trên production, "
    f"temperature {SHOWN[1]} fit trên dữ liệu giống production đưa ECE về {SHOWN[3]}", body))
print(SHOWN)
