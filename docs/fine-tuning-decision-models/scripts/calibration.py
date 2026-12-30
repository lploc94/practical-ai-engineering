"""Temperature, chỉ số xác suất và so sánh hai model cho decision model. Chỉ dùng thư viện chuẩn.

Một dòng kết quả là (logits, target): hai danh sách cùng độ dài và CÙNG thứ tự option. target là phân
phối: nhãn cứng là 1.0 ở đáp án đúng, nhãn mềm là xác suất của từng option.
"""

import math
import random
import sys
from decimal import Context, Decimal, localcontext


def check(rows) -> list:
    """Các dòng với target đã chuẩn hoá về tổng đúng 1 (chấp nhận sai số làm tròn 1e-6), hoặc ValueError nếu
    có dòng hỏng: NaN, lệch số option, target không phải phân phối."""
    out = []
    for i, (logits, target) in enumerate(rows):
        if len(logits) != len(target) or len(logits) < 2:
            raise ValueError(f"dòng {i}: logits và target phải cùng độ dài, từ 2 option")
        if not all(map(math.isfinite, logits)):
            raise ValueError(f"dòng {i}: logits có NaN hoặc vô cực")
        total = math.fsum(target)
        if not all(0 <= t <= 1 for t in target) or not math.isclose(total, 1, abs_tol=1e-6):
            raise ValueError(f"dòng {i}: target không phải phân phối xác suất")
        out.append((logits, [t / total for t in target]))
    if not out:
        raise ValueError("không có dòng nào")
    return out


def _check_temperature(temperature):
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError("temperature phải là số dương hữu hạn")


def _gaps(logits):
    """Khoảng cách tới logit lớn nhất. Cộng một hằng số vào mọi logit không đổi kết quả."""
    top = max(logits)
    return [top - x for x in logits]


def _probs(gaps, temperature):
    e = [math.exp(-g / temperature) for g in gaps]
    total = math.fsum(e)
    return [x / total for x in e]


def softmax(logits, temperature=1.0):
    if not all(map(math.isfinite, logits)):
        raise ValueError("logits có NaN hoặc vô cực")
    _check_temperature(temperature)
    return _probs(_gaps(logits), temperature)


def nll(rows, temperature=1.0) -> float:
    rows, terms = check(rows), []
    _check_temperature(temperature)
    for logits, target in rows:
        gaps = _gaps(logits)
        log_sum = math.log(math.fsum(math.exp(-g / temperature) for g in gaps))
        terms += [t * (g / temperature + log_sum) for t, g in zip(target, gaps) if t]
    return math.fsum(terms) / len(rows)


def fit_temperature(rows):
    """Temperature làm NLL nhỏ nhất. Trả (T, None), hoặc (None, lý do) khi không xác định được T hữu hạn.

    Gọi gap là khoảng cách từ mỗi logit tới logit lớn nhất. NLL lồi theo beta = 1/T, đạo hàm là
    E_target[gap] - E_p[gap]. Dấu của nó ở beta = 0 và beta = vô cực cho biết nghiệm có tồn tại không, nên
    không cần chọn trước khoảng tìm."""
    data = [(_gaps(z), t) for z, t in check(rows)]
    scale = max(g for gaps, _ in data for g in gaps)
    if scale == 0:
        return None, "logits của mọi option bằng nhau"
    data = [([g / scale for g in gaps], t) for gaps, t in data]
    if not any(t > 0 and g > 0 for gaps, target in data for t, g in zip(target, gaps)):
        return None, "toàn bộ target nằm ở option có logit cao nhất: T càng nhỏ càng tốt"

    def excess(probs):
        """E_p[gap] - E_target[gap], cộng từng chênh lệch nhỏ để không mất chữ số có nghĩa."""
        return math.fsum(g * (p - t) for (gaps, target), ps in zip(data, probs) for g, p, t in zip(gaps, ps, target))

    # p và t mỗi số lệch tối đa vài ulp của 1, nên tổng lệch tối đa chừng này. Nhỏ hơn thì dấu không đáng tin.
    rounding = 4 * sys.float_info.epsilon * math.fsum(g for gaps, _ in data for g in gaps)
    if excess([1 / len(gaps)] * len(gaps) for gaps, _ in data) <= rounding:
        return None, "logits không báo trước đáp án, hoặc tín hiệu nhỏ hơn sai số làm tròn"

    def too_flat(beta):
        return excess(_probs(gaps, 1 / beta) for gaps, _ in data) > 0

    low = high = 1.0
    while not too_flat(low):
        low /= 2
    while too_flat(high):
        high *= 2
    while low < (mid := (low + high) / 2) < high and high - low > 1e-12 * high:
        if too_flat(mid):
            low = mid
        else:
            high = mid
    return 2 * scale / (low + high), None


def judged(rows, temperature=1.0):
    """[(xác suất của đáp án được chọn, khả năng đáp án đó đúng theo target)].

    Nhãn cứng cho 0 hoặc 1. Nhãn mềm 0.7/0.3 cho 0.7 hoặc 0.3, nên không dòng nào bị bỏ và ECE so với
    chính phân phối nhãn thay vì với đáp án đa số."""
    out = []
    for logits, target in check(rows):
        p = softmax(logits, temperature)
        best = p.index(max(p))
        out.append((p[best], target[best]))
    return out


def brier(rows, temperature=1.0) -> float:
    rows = check(rows)
    return sum(sum((p - t) ** 2 for p, t in zip(softmax(z, temperature), y)) for z, y in rows) / len(rows)


def _check_pairs(pairs) -> list:
    pairs = list(pairs)
    if not pairs or not all(0 <= x <= 1 for pair in pairs for x in pair):
        raise ValueError("cần ít nhất một cặp, mọi giá trị nằm trong [0, 1]")
    return pairs


def ece(pairs, bins=10) -> float:
    pairs = _check_pairs(pairs)
    if type(bins) is not int or bins < 1:
        raise ValueError("bins phải là số nguyên dương")
    groups: dict[int, list] = {}
    for p, right in pairs:
        groups.setdefault(min(int(p * bins), bins - 1), []).append(right - p)
    return sum(abs(math.fsum(g)) for g in groups.values()) / len(pairs)


def _check_share(name, value):
    if not 0 <= value <= 1:
        raise ValueError(f"{name} phải nằm trong [0, 1]")


def coverage_at_error(pairs, max_error=0.05):
    """Phần lớn nhất tự động duyệt được mà tỉ lệ sai kỳ vọng trong phần đó không quá max_error, tính trên
    TẤT CẢ các dòng. Trả (tỉ lệ duyệt, ngưỡng) hoặc (0.0, None). Các câu cùng xác suất được duyệt cùng nhau.

    Cộng bằng Decimal: 0.95 là đúng 0.95, nên kết quả ở sát biên không đổi theo số dòng."""
    _check_share("max_error", max_error)
    ranked = sorted(_check_pairs(pairs), key=lambda x: -x[0])
    best, right_sum = (0.0, None), Decimal(0)
    with localcontext(Context(prec=28)):        # không phụ thuộc độ chính xác Decimal của chương trình gọi
        need = 1 - Decimal(repr(float(max_error)))
        for i, (p, right) in enumerate(ranked, 1):
            right_sum += Decimal(repr(float(right)))
            if (i == len(ranked) or ranked[i][0] < p) and right_sum >= need * i:
                best = (i / len(ranked), p)
    return best


def confident_errors(pairs, at=0.9) -> float:
    """Số câu sai (kỳ vọng, nếu nhãn mềm) có xác suất từ `at` trở lên."""
    _check_share("at", at)
    return math.fsum(1 - right for p, right in _check_pairs(pairs) if p >= at)


def collapse_signals(rows) -> set[str]:
    """Hai tín hiệu cảnh báo Laya dùng. Đây là lý do để xem phân phối dự đoán, chưa phải kết luận: model
    quá tự tin cũng có thể có cross-entropy gần ln K.

    logit_range: khoảng logits trung bình dưới 0.05. near_ln_k: cross-entropy cách ln K không quá 2%."""
    rows, out = check(rows), set()
    if sum(max(z) - min(z) for z, _ in rows) / len(rows) < 0.05:
        out.add("logit_range")
    uniform = sum(math.log(len(z)) for z, _ in rows) / len(rows)
    if abs(nll(rows) - uniform) <= 0.02 * uniform:
        out.add("near_ln_k")
    return out


def optimizer_updates(items, micro_batch, grad_accum, epochs) -> int:
    return epochs * math.ceil(math.ceil(items / micro_batch) / grad_accum)


def paired_bootstrap(groups, before, after, draws=2000, seed=0):
    """(chênh lệch sau - trước, cận dưới, cận trên của khoảng 95%), lấy mẫu lại theo nhóm.

    before/after: đúng hay sai trên cùng các câu. Khoảng này quá hẹp khi có ít nhóm; hãy báo kèm số nhóm."""
    if not len(groups) == len(before) == len(after):
        raise ValueError("ba danh sách phải cùng độ dài")
    if draws < 40:
        raise ValueError("cần từ 40 lượt để mỗi đuôi 2.5% có ít nhất một lượt")
    by_group: dict = {}
    for g, b, a in zip(groups, before, after):
        s = by_group.setdefault(g, [0, 0])
        s[0] += a - b
        s[1] += 1
    if len(by_group) < 2:
        raise ValueError("cần ít nhất 2 nhóm độc lập")
    cells, rng, diffs = list(by_group.values()), random.Random(seed), []
    for _ in range(draws):
        pick = rng.choices(cells, k=len(cells))
        diffs.append(sum(d for d, _ in pick) / sum(n for _, n in pick))
    diffs.sort()
    mean = (sum(after) - sum(before)) / len(groups)
    return mean, diffs[int(0.025 * draws)], diffs[int(0.975 * draws) - 1]
