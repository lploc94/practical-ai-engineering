import math
import random
from decimal import getcontext, localcontext
from calibration import (brier, collapse_signals, confident_errors, coverage_at_error, ece, fit_temperature, judged,
                         nll, optimizer_updates, paired_bootstrap, softmax)


def simulate(n, scale, seed, k=4):
    """Nhãn rút từ softmax(z); model báo logits z*scale, nên T đúng là scale."""
    rng, rows = random.Random(seed), []
    for _ in range(n):
        z = [rng.gauss(0, 1.5) for _ in range(k)]
        y = rng.choices(range(k), softmax(z))[0]
        rows.append(([x * scale for x in z], [float(i == y) for i in range(k)]))
    return rows


def rejects(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except ValueError:
        return True
    return False


# tìm lại được T ở cả hai phía của 1; T không đổi đáp án
for scale in (0.5, 2.5):
    rows = simulate(4000, scale, 1)
    t, reason = fit_temperature(rows)
    assert reason is None and abs(t / scale - 1) < 0.1, (scale, t)
    assert nll(rows, t) < min(nll(rows), nll(rows, t * 1.05), nll(rows, t / 1.05))
    raw, cal = judged(rows), judged(rows, t)
    assert [r for _, r in raw] == [r for _, r in cal]
    assert ece(cal) < 0.03 < ece(raw) and brier(rows, t) < brier(rows)
# nghiệm biết trước, kể cả rất xa 1
for scale in (0.001, 0.01, 1, 25, 1000):
    t, _ = fit_temperature([([scale * math.log(3), 0], [0.75, 0.25])])
    assert math.isclose(t, scale, rel_tol=1e-6), (scale, t)
# model tự tin rất cao nhưng đúng phân phối: T = 1, không bị coi là "đúng tuyệt đối"
for z in ([10.0, 0.0], [22.0, 0.0], [0.0, -200.0], [30.0, 5.0, 0.0]):
    assert math.isclose(fit_temperature([(z, softmax(z))])[0], 1, rel_tol=1e-6), z
# target làm tròn, và cộng hằng số vào logits: cùng một T
shifted = [fit_temperature([([c + 0.5, c], [0.7499995, 0.25])])[0] for c in (0, 1, 64, -1024)]
assert all(math.isclose(t, 0.5 / math.log(0.7499995 / 0.25), rel_tol=1e-6) for t in shifted), shifted
# target làm tròn phải được chuẩn hoá trước khi fit: bỏ bước đó thì T ở đây lệch hơn 40%
t = fit_temperature([([0.5, 0.0], [0.5000001, 0.4999994])])[0]
assert math.isclose(t, 0.5 / math.log(0.5000001 / 0.4999994), rel_tol=1e-3), t
# tín hiệu rất yếu nhưng có thật thì vẫn ra T; đều tuyệt đối thì không
for gap in (1e-3, 1e-9, 1e-12):
    assert math.isclose(fit_temperature([([gap, 0.0], softmax([gap, 0.0]))])[0], 1, rel_tol=1e-2), gap
for k in (2, 3, 7):
    assert fit_temperature([([float(i) for i in range(k)], [1 / k] * k)] * 100)[0] is None, k
# không có T hữu hạn: ba lý do khác nhau
reasons = [fit_temperature([row] * 50) for row in (
    ([3.0, 0.0], [1.0, 0.0]), ([1.0, 1.0], [1.0, 0.0]), ([0.0, 3.0], [1.0, 0.0]))]
assert all(t is None for t, _ in reasons) and len({r for _, r in reasons}) == 3
# hai option cùng logit cao nhất: không có T hữu hạn, dù đáp án được chọn có thể sai
for target in ([0.0, 1.0, 0.0], [0.5, 0.5, 0.0]):
    row = ([1.0, 1.0, 0.0], target)
    t, reason = fit_temperature([row])
    assert t is None and judged([row])[0][1] < 1 and "đều đúng" not in reason    # không được báo là đúng hết
# logits một thứ tự, target thứ tự khác (kiểu lỗi Laya #1811): T rất cao hoặc không tồn tại
good = simulate(2000, 1.0, 3)
bad_t = fit_temperature([(z[1:] + z[:1], y) for z, y in good])[0]
assert abs(fit_temperature(good)[0] - 1) < 0.1 and (bad_t is None or bad_t > 4)

# dữ liệu hỏng bị từ chối ở mọi hàm, không cho ra con số
for row in (([float("nan"), 0.0], [1.0, 0.0]), ([0.0, 0.0], [0.0, 0.0, 1.0]), ([1.0, 0.0], [0.5, 0.4]), ([1.0], [1.0])):
    assert all(rejects(f, [row]) for f in (nll, brier, judged, fit_temperature, collapse_signals)), row
for t in (0, -1, float("nan"), float("inf")):
    assert all(rejects(f, good, t) for f in (nll, judged, brier)) and rejects(softmax, [1, 0], t)
assert rejects(softmax, [float("nan"), 0]) and rejects(nll, [])
for f in (ece, coverage_at_error, confident_errors):
    assert rejects(f, []) and rejects(f, [(float("nan"), 1.0)]) and rejects(f, [(0.9, 1.5)])
for b in (0, -1, True, 2.5):
    assert rejects(ece, [(0.6, 1.0)], bins=b)
for share in (-0.1, 5, float("nan")):
    assert rejects(coverage_at_error, [(0.95, 0.0)], share) and rejects(confident_errors, [(0.95, 0.0)], share)
assert softmax([1, 0], 1e-320) == [1, 0] and nll([([1, 0], [1, 0])], 1e-320) == 0

# nhãn mềm: model nói đúng phân phối thì ECE bằng 0; câu hoà không bị bỏ khỏi mẫu số
assert ece(judged([([math.log(2), 0.0], [2 / 3, 1 / 3])])) < 1e-12
mixed = judged([([math.log(3), 0.0], [1.0, 0.0])] + [([1.0, 0.0], [0.5, 0.5])] * 9)
assert len(mixed) == 10 and coverage_at_error(mixed) == (0.1, 0.75)

# T > 1 thường kéo giá trị kỳ vọng của score về giữa, nhưng không phải luôn luôn
level = lambda p: sum(i * x for i, x in enumerate(p))
assert level(softmax([0, 1, 4])) > level(softmax([0, 1, 4], 3)) > 1
assert 1.5 < level(softmax([0, 3, 0, 2])) < level(softmax([0, 3, 0, 2], 2))
assert math.isclose(level(softmax([0, 3, 0, 2], 1e6)), 1.5, abs_tol=1e-5)

# coverage: câu cùng xác suất được duyệt cùng nhau
pairs = [(0.99, 1.0)] * 19 + [(0.95, 0.0)] + [(0.6, 0.0)] * 5
assert coverage_at_error(pairs, 0.05) == (20 / 25, 0.95)
assert coverage_at_error([(0.9, 1.0), (0.9, 0.0)], 0.05) == (0.0, None)
# đúng bằng mức lỗi cho phép thì đạt, dù lặp bao nhiêu lần; cao hơn thì không
for n in (1, 10, 1000, 1_200_000):
    assert coverage_at_error([(0.95, 0.95)] * n) == (1.0, 0.95)
assert coverage_at_error([(0.95, 0.9499999999995)])[0] == 0
with localcontext() as ctx:         # chương trình gọi đổi độ chính xác Decimal
    ctx.prec = 6
    assert coverage_at_error([(0.95, 0.94999)] * 1000)[0] == 0 and getcontext().prec == 6
for wrong, total, limit in ((1, 10, 0.1), (3, 10, 0.3), (1, 100, 0.01), (7, 100, 0.07)):
    exact = [(0.9, 0.0)] * wrong + [(0.9, 1.0)] * (total - wrong)
    assert coverage_at_error(exact, limit)[0] == 1 and coverage_at_error(exact + [(0.9, 0.0)], limit)[0] == 0
edge = [(0.899, 0.0), (0.9, 0.0), (0.901, 0.0), (0.99, 1.0)]
assert confident_errors(edge) == 2 and confident_errors(edge, at=0.95) == 0

# gộp che lỗi theo task: một task quá tự tin, một task thiếu tự tin
over, under = [(0.75, float(i < 50)) for i in range(100)], [(0.75, 1.0)] * 100
assert ece(over + under) == 0 and ece(over) == ece(under) == 0.25

# số update khớp hai trường hợp Laya in ra
assert optimizer_updates(5600, 8, 8, 4) == 352 and optimizer_updates(1100, 8, 8, 4) == 72
# hai tín hiệu sập tách rời nhau; model quá tự tin cũng bật tín hiệu ln K dù không hề sập
assert collapse_signals([([0.01, 0.0], [1.0, 0.0])]) == {"logit_range", "near_ln_k"}
assert collapse_signals([([0.04, 0.0], [1.0, 0.0])]) == {"logit_range"}
overconfident = [([3.0, 0.0], [1.0, 0.0])] * 110 + [([3.0, 0.0], [0.0, 1.0])] * 30
assert collapse_signals(overconfident) == {"near_ln_k"} and collapse_signals(good) == set()

# bootstrap: 100 nhóm, 30 nhóm tăng 1. Độ lệch chuẩn của trung bình là sqrt(0.3*0.7/100) = 0.0458
mean, low, high = paired_bootstrap(list(range(100)), [0] * 100, [1] * 30 + [0] * 70)
assert mean == 0.3 and abs(low - 0.21) <= 0.02 and abs(high - 0.39) <= 0.02, (low, high)
# lặp mỗi câu 10 lần trong cùng nhóm không làm khoảng hẹp lại
ten = paired_bootstrap([g for g in range(100) for _ in range(10)], [0] * 1000, [1] * 300 + [0] * 700)
assert all(math.isclose(x, y) for x, y in zip(ten, (mean, low, high)))
assert rejects(paired_bootstrap, ["t"] * 10, [0] * 10, [1] * 10) and rejects(paired_bootstrap, [1, 2], [0, 0], [1, 1], draws=1)
print("ok calibration")
