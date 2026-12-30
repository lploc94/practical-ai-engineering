# Fine-tune Decision Model

Một team dùng decision model để định tuyến ticket hỗ trợ. Model chọn sai đội khoảng 1/5 số lần, nên họ gom 3.000 ticket đã xử lý, fine-tune qua đêm. Sáng ra validation loss giảm đều, accuracy trên tập validation tăng rõ. Lên production thì khác: ticket dài bị phân sai nhiều hơn trước, model gần như không bao giờ chọn "không đội nào phù hợp", và những câu sai lại có xác suất 0.95 nên lọt qua ngưỡng tự động.

Tình huống trên là minh họa, nhưng từng lỗi trong đó đều đã có người đo. Một nghiên cứu train model 4B trên dữ liệu phân loại intent: validation loss giảm đều trong khi điểm trên benchmark quyết định chung tụt từ 81.4% xuống 74.9% [2]. Decision model khó fine-tune hơn vẻ ngoài của nó, vì bạn cần giữ được cả hai thứ: đáp án đúng, và xác suất còn đáng tin để code đặt ngưỡng.

Bài này đi theo thứ tự:

- **Phần 1 — Nền tảng:** fine-tune sửa được gì, thử gì trước khi train, train phần nào của model, loss nào, và vì sao xác suất hỏng.
- **Phần 2 — Dữ liệu và huấn luyện:** định dạng bản ghi, nhãn, số lượng, độ phủ, dữ liệu tổng hợp, cách chia tập, cấu hình và công cụ. Phần lớn công sức nằm ở đây.
- **Phần 3 — Thiết kế và vận hành:** calibrate lại, đánh giá, kiểm phần bị hỏng ngầm, đưa lên production, failure modes và checklist.

> Bản tháng 12/2026. Nguồn đối chiếu ngày 30/12/2026; repo mở đọc ở các commit ghi trong phần nguồn. Con số về model là do nguồn được trích tự báo cáo, phần lớn trên benchmark và dữ liệu của chính họ. **Ngoại lệ là các số ghi [24]:** tôi tự đo ngày 29/12/2026 trên một bài toán tiếng Việt nhỏ, mỗi cấu hình train một lần ([§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt)). Code trong `scripts/` chạy bằng Python 3 không cần thư viện ngoài và có test, dùng để kiểm dữ liệu và calibrate, không dùng để train. Thuật ngữ và tên tham số giữ nguyên tiếng Anh.

Tài liệu liên quan: [Decision Models](../decision-models/) (loại câu hỏi, xác suất, đặt ngưỡng; nên đọc trước), [Fine-tuning](../fine-tuning/) (LoRA, GPU, chi phí, serving adapter cho LLM sinh văn bản), [Evaluation](../evaluation/) (thống kê, golden dataset).

---

## Mục lục

- [Tra cứu nhanh](#tra-cứu-nhanh)
- [Phần 1 — Nền tảng](#phần-1--nền-tảng)
  - [1.1 Khác gì fine-tune một LLM sinh văn bản](#11-khác-gì-fine-tune-một-llm-sinh-văn-bản)
  - [1.2 Thử gì trước khi train](#12-thử-gì-trước-khi-train)
  - [1.3 Fine-tune được lợi ở đâu](#13-fine-tune-được-lợi-ở-đâu)
  - [1.4 Train head, LoRA hay toàn bộ weights](#14-train-head-lora-hay-toàn-bộ-weights)
  - [1.5 Loss: bắt đầu bằng cross-entropy](#15-loss-bắt-đầu-bằng-cross-entropy)
- [Phần 2 — Dữ liệu và huấn luyện](#phần-2--dữ-liệu-và-huấn-luyện)
  - [2.1 Một bản ghi gồm những gì](#21-một-bản-ghi-gồm-những-gì)
  - [2.2 Nhãn](#22-nhãn)
  - [2.3 Cần bao nhiêu dữ liệu](#23-cần-bao-nhiêu-dữ-liệu)
  - [2.4 Phủ đủ dạng câu, độ dài và số option](#24-phủ-đủ-dạng-câu-độ-dài-và-số-option)
  - [2.5 Ca khó: đáp án vắng mặt, thiếu bằng chứng, minimal pair](#25-ca-khó-đáp-án-vắng-mặt-thiếu-bằng-chứng-minimal-pair)
  - [2.6 Dữ liệu tổng hợp và nhãn từ model lớn](#26-dữ-liệu-tổng-hợp-và-nhãn-từ-model-lớn)
  - [2.7 Chia tập](#27-chia-tập)
  - [2.8 Thứ tự option](#28-thứ-tự-option)
  - [2.9 Cấu hình khởi điểm](#29-cấu-hình-khởi-điểm)
  - [2.10 Công cụ và model](#210-công-cụ-và-model)
  - [2.11 Một lần làm thật: guardrail cho bot bán hàng tiếng Việt](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt)
- [Phần 3 — Thiết kế và vận hành](#phần-3--thiết-kế-và-vận-hành)
  - [3.1 Calibrate lại sau khi train](#31-calibrate-lại-sau-khi-train)
  - [3.2 Đánh giá: so cái gì với cái gì](#32-đánh-giá-so-cái-gì-với-cái-gì)
  - [3.3 Những thứ hỏng ngầm khi train](#33-những-thứ-hỏng-ngầm-khi-train)
  - [3.4 Train và serve phải giống nhau](#34-train-và-serve-phải-giống-nhau)
  - [3.5 Phát hành và bảo trì](#35-phát-hành-và-bảo-trì)
  - [3.6 Một quy trình gọn từ đầu đến cuối](#36-một-quy-trình-gọn-từ-đầu-đến-cuối)
  - [3.7 Failure modes thường gặp](#37-failure-modes-thường-gặp)
  - [3.8 Checklist](#38-checklist)
- [Nguồn tham khảo](#nguồn-tham-khảo)

---

## Tra cứu nhanh

| Câu hỏi | Trả lời ngắn | Chi tiết |
|---|---|---|
| Có nên fine-tune không? | Sửa câu hỏi, calibrate lại và thử base lớn hơn trước. Train khi cả ba không đủ | [§1.2](#12-thử-gì-trước-khi-train) |
| Đáp án đúng nhưng xác suất sai? | Không train. Fit lại temperature trên dữ liệu của bạn | [§3.1](#31-calibrate-lại-sau-khi-train) |
| Train phần nào? | LoRA. Chỉ train head hầu như không tăng accuracy | [§1.4](#14-train-head-lora-hay-toàn-bộ-weights) |
| Loss nào? | Cross-entropy trên các option hợp lệ. Loss khác chưa cho lợi ích rõ | [§1.5](#15-loss-bắt-đầu-bằng-cross-entropy) |
| Cần bao nhiêu nhãn? | Vài trăm để thử quy trình, khoảng 1.000 trở lên để đo được cải thiện vài điểm | [§2.3](#23-cần-bao-nhiêu-dữ-liệu) |
| Validation tăng mà production tệ đi? | Validation cùng phân phối với train. Cần tập đánh giá riêng | [§2.4](#24-phủ-đủ-dạng-câu-độ-dài-và-số-option), [§3.2](#32-đánh-giá-so-cái-gì-với-cái-gì) |
| Model né "không đáp án nào đúng"? | Thêm ca mà fallback là đáp án đúng | [§2.5](#25-ca-khó-đáp-án-vắng-mặt-thiếu-bằng-chứng-minimal-pair) |
| Tiếng Việt không dấu, teencode? | Sinh thêm các kiểu gõ từ cùng một câu, giữ chung nhóm, và báo điểm riêng từng kiểu | [§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt) |
| Đảo thứ tự option thì đổi đáp án? | Shuffle khi train, sắp xếp cố định khi serve | [§2.8](#28-thứ-tự-option) |
| Loss đứng yên ở `ln(số option)`? | Có thể model đã sập về phân phối đều. Kiểm số lần cập nhật weights và cách gắn nhãn | [§3.3](#33-những-thứ-hỏng-ngầm-khi-train) |
| Chép adapter sang máy khác thì xác suất lệch? | Temperature không nằm trong file LoRA | [§3.4](#34-train-và-serve-phải-giống-nhau) |

---

# Phần 1 — Nền tảng

## 1.1 Khác gì fine-tune một LLM sinh văn bản

Decision model nhận state và một câu hỏi có sẵn đáp án, rồi trả phân phối xác suất trên các đáp án đó ([Decision Models §1.3](../decision-models/#13-bên-trong-prefill-rồi-chấm-điểm-các-lựa-chọn)). Vì vậy fine-tune nó khác ở bốn điểm:

| | LLM sinh văn bản | Decision model |
|---|---|---|
| Đích của mỗi ví dụ | Cả chuỗi câu trả lời | Một phân phối trên K option |
| Kết quả cần đúng | Nội dung | Đáp án **và** xác suất |
| Dễ hỏng ngầm | Format, giọng văn | Calibration, thứ tự option, câu hỏi ngoài dữ liệu train |
| Thêm một bước sau train | Không bắt buộc | Fit lại temperature, đặt lại ngưỡng |

Điểm thứ hai quan trọng nhất. Code của bạn thường có dòng kiểu "xác suất trên 0.9 thì tự làm". Một lần fine-tune tăng accuracy vẫn có thể làm hệ thống tệ đi nếu những câu sai trở nên tự tin hơn. Trong nghiên cứu của Geuter và Alvarez-Melis, ba trong số các model được train có accuracy tăng nhưng điểm calibration giảm 0.6 đến 2.2 điểm [1].

## 1.2 Thử gì trước khi train

Đi lần lượt từ việc rẻ nhất. Hướng dẫn của Strands Decider đi theo cùng hướng: sửa lời, calibrate lại, model lớn hơn, rồi mới fine-tune [5]. Danh sách dưới đây chèn thêm bước 2 và 3.

![Sáu việc theo thứ tự nên thử: viết lại câu hỏi, đưa phép tính ra code, thêm hoặc tách câu hỏi, calibrate lại, đổi base tốt hơn, cuối cùng mới fine-tune](images/before-training.svg)

1. **Viết lại câu hỏi và mô tả option.** Một thử nghiệm với Jev trên bài toán 5 nhãn, 453 câu: thay mô tả một câu bằng mô tả chi tiết có định nghĩa và mục "không dùng khi" đưa accuracy từ 49.4% lên 65.1%, không train gì (một lần chạy) [16]. Tôi gặp kết quả tương tự: thêm tiêu chí "có", tiêu chí "không" và vài ví dụ đưa accuracy từ 86.2% lên 92.5% (+6.3 [+2.3, +10.4]) [24]. Một câu hỏi tưởng phải train mới dùng được, bắt đúng 1/12 ca, lên 12/12, đổi lại 3 trên 14 câu hợp lệ bị báo nhầm.

   **Lời hỏi cũng có thể quá khớp với một miền.** Cùng lời hỏi mới đó làm accuracy trên bộ câu *ngoài* miền tụt 7.7 điểm [−10.1, −5.2], vì tiêu chí "không" chỉ tả chuyện mua sắm bình thường [24]. Hãy viết tiêu chí "không" theo ranh giới của khái niệm, đừng liệt kê các tình huống quen thuộc, và chấm lời hỏi mới trên cả tập ngoài miền.
2. **Đưa phép tính ra khỏi model.** Kev trả lời câu hỏi về hạn chót kém vì không trừ được ngày. Tính sẵn số ngày trong code rồi đưa vào state nâng accuracy từ 0.575 lên 0.963 [4a]. Fine-tune còn có thể làm kỹ năng này mòn đi: từ 0.82 xuống 0.72 [4].
3. **Thêm hoặc tách câu hỏi.** Khi nhãn phụ thuộc một quy ước riêng của công ty, hỏi thẳng quy ước đó thường rẻ hơn dạy nó qua hàng nghìn ví dụ. Trên một bộ dữ liệu dựng sẵn, thêm một câu hỏi cho Jev cùng 140 nhãn đưa accuracy từ 0.768 lên 0.870 [13]. Cách tự động tìm ra câu hỏi đó chỉ trúng 3 trên 12 lần, nên đừng coi là chắc ăn.
4. **Calibrate lại.** Nếu đáp án đã đúng mà xác suất lệch, chỉ cần fit temperature ([§3.1](#31-calibrate-lại-sau-khi-train)). Cùng thử nghiệm trên: một lớp hiệu chỉnh nhỏ học từ 87 nhãn hạ ECE từ 0.151 xuống 0.030, accuracy gần như giữ nguyên [13].
5. **Đổi sang base tốt hơn.** Điểm chưa fine-tune của họ Qwen3.5 trên 7 tập: 0.8B 48.9, 4B 76.8, 9B 82.2, 27B 86.5 [1]. Từ 0.8B lên 4B được 28 điểm, lớn hơn mọi mức tăng do fine-tune trong cùng bài.
6. **Fine-tune.** Khi năm bước trên không đủ, hoặc bạn cần model nhỏ hơn vì độ trễ và chi phí.

Dùng API đóng thì bước 6 có thể không tồn tại. Theo một bài tổng hợp cập nhật ngày 18/11/2026, Jev, Gemini Decision 1 và OpenAI Decisions API đều chưa cho fine-tune [15]. Đây là nguồn thứ cấp; tôi chưa tìm được câu xác nhận trong tài liệu của OpenAI. Khi đó còn hai đường: hiệu chỉnh trên đầu ra của API, hoặc chuyển sang model open-weight. Cloudflare có nhận fine-tune Clef cùng đội kỹ sư của họ, và nói sẽ mở nền tảng tự phục vụ sau [12]. Có một đường thứ ba là train classifier riêng từ nhãn của hệ thống đang chạy ([§2.6](#26-dữ-liệu-tổng-hợp-và-nhãn-từ-model-lớn)).

**Dấu hiệu fine-tune sẽ không giúp:**

- Đáp án không suy ra được từ state. Ví dụ mức ưu tiên do trưởng nhóm đặt theo thông tin ngoài ticket. Model chỉ học được cách đoán theo thói quen.
- Người gán nhãn không thống nhất với nhau ([§2.2](#22-nhãn)).
- Câu hỏi cần kiến thức mà base không có. Kev 9B đạt 0.540 trên MMLU-Pro khi chưa train và 0.545 sau khi train [4].

## 1.3 Fine-tune được lợi ở đâu

Các nghiên cứu không cho một con số chung. Chúng cho một quy luật: **model càng yếu so với bài toán, và bài toán càng hẹp, thì lợi càng lớn.**

| Trường hợp | Kết quả | Nguồn |
|---|---|---|
| Gemma 4 31B, quyết định tổng quát | 79.6 → 84.4 (+4.8 ±2.0) | [1] |
| Qwen3.6 27B, cùng recipe | +2.2 ±2.2 | [1] |
| Gemma 4 12B, cùng recipe | −0.4 ±1.8 | [1] |
| Qwen3.5 4B, cùng recipe rồi sửa ba chỗ | 63.6 → 63.0, sau khi sửa → 66.6 | [1] |
| Qwen3.5 4B, LoRA có ràng buộc về model gốc | 81.4 → 84.0 trên JevBench | [2] |
| Kev 4B, JevBench phần khó | +9.0 [+2.7, +15.3] | [4] |
| Kev, khiếu nại tài chính thật, cùng nguồn với train | +7 đến +24 điểm | [4] |

Li và Wagle tóm lại: fine-tune cho lợi ích có trọng điểm, không phải lợi ích phổ quát; model mạnh hưởng ít dần và có thể bị kéo lùi [2]. Hãy đọc hai dòng cuối bảng cùng nhau: mức tăng trên dữ liệu cùng nguồn với train thường lớn hơn nhiều so với mức tăng ở nơi khác.

## 1.4 Train head, LoRA hay toàn bộ weights

Decision model đọc đáp án theo một trong hai kiểu: lấy xác suất của token chữ cái hoặc chữ số có sẵn trong vocabulary, hoặc gắn thêm một *head* nhỏ chấm điểm từng option. Bạn có ba lựa chọn khi train:

| Cách | Kết quả đo được | Dùng khi |
|---|---|---|
| **Chỉ train head**, đóng băng phần còn lại | 31B: 78.9, không hơn chưa train (79.6) [1]. Laya với 140 nhãn: 0.659, kém cả bản gốc 0.722 [13] | Chỉ cần sửa calibration |
| **LoRA** | 31B: 84.4 có train head, 84.9 khi giữ nguyên head [1] | Mặc định |
| **Toàn bộ weights** | 4B: 74.9–81.4 so với 81.4 ban đầu; LoRA hơn với p=0.01 [2]. Laya (model rất nhỏ), 140 nhãn: 0.722 → 0.896 [13] | Model rất nhỏ, và chấp nhận rủi ro ở câu hỏi khác |

Phần tạo ra khác biệt là LoRA, không phải kiểu head. Rank cũng ít quan trọng: rank 16, 64 và 128 cho 84.7, 84.5 và 84.9 trong một lần chạy mỗi mức [1].

Train toàn bộ weights có cái giá khó thấy. Laya trong ví dụ trên tăng mạnh ở câu hỏi được train, nhưng trên 8 câu hỏi không được train, nó đổi đáp án ở trung bình 42% item [13]. Nếu một model phục vụ nhiều câu hỏi, đó là rủi ro lớn. Nghiên cứu trên ảnh cũng thấy hiện tượng này: fine-tune toàn bộ hơn 2% trong phân phối nhưng kém 7% ngoài phân phối so với chỉ train lớp cuối [22].

**Chọn base đã instruction-tuned.** Gemma bản base đạt 64.0, bản instruction-tuned đạt 78.9 với cùng prompt. Sau khi train, bản base mới lên 70.3, vẫn thua bản instruction-tuned chưa train [1].

## 1.5 Loss: bắt đầu bằng cross-entropy

Với một câu có K option, lấy softmax trên đúng K logits hợp lệ rồi tính cross-entropy với phân phối đích. Nếu nhãn cứng, đích là 1 ở đáp án đúng. Nếu nhãn mềm, đích là phân phối đó.

Cross-entropy là một *strictly proper scoring rule*: về lý thuyết, model đạt loss thấp nhất khi nói đúng xác suất thật. Phần thưởng kiểu "đúng thì +1" không có tính chất này. Nó khuyến khích dồn 100% vào option dễ đúng nhất, tức là phá calibration [3]. Model vẫn quá tự tin sau cross-entropy vì dữ liệu hữu hạn, và bước calibrate sửa phần đó.

Các loss khác nghe hấp dẫn, nhưng bằng chứng hiện có yếu:

- **Focal, Brier, expected utility:** khi đóng băng model 4B và chỉ train head, sau khi fit temperature không loss nào giảm ECE thêm quá 0.01 so với cross-entropy; focal còn mất 2.1 ±1.7 điểm accuracy [1].
- **Label smoothing, CE + Brier, focal ở Kev:** không ứng viên nào qua tiêu chí phát hành [4]. Clef thì có dùng label smoothing và Brier [12], nhưng không công bố phép so sánh tách riêng trong bài giới thiệu.
- **RLCD** (kiểu reinforcement learning cho phân phối): Wilson Wu đo thấy gradient của nó gần như cùng hướng với đạo hàm trực tiếp (cosine 0.999) [3]. Một phép so trên Laya với 3 seed cho chênh lệch accuracy trung bình +0.0002, đổi dấu giữa các seed; RLCD ổn định giữa các seed hơn (độ lệch chuẩn 0.0016 so với 0.0155), nên Laya giữ nó làm mặc định [7a]. Khi đã có sẵn nhãn, cross-entropy là điểm bắt đầu đơn giản hơn.

**Mức `score` có thứ tự.** Cross-entropy thường coi nhầm mức 1 thành 2 cũng nặng như nhầm thành 5. Strands Decider thêm `ordinal_smoothing` 0.1 để chia một ít xác suất cho mức kề [5]. Dù có dùng hay không, hãy báo cáo thêm MAE theo mức, vì accuracy không thấy được lỗi này.

---

# Phần 2 — Dữ liệu và huấn luyện

## 2.1 Một bản ghi gồm những gì

Mỗi bản ghi là một quyết định:

```json
{"group": "ticket-812",
 "state": "Tôi bị trừ tiền hai lần cho đơn DH-1042, xin kiểm tra giúp.",
 "question": {"type": "choice",
              "instructions": "Đội nào nên xử lý ticket này?",
              "criteria": {"billing": "Thanh toán, hoá đơn, trừ tiền sai",
                           "tech": "Ứng dụng lỗi, không đăng nhập được",
                           "none": "Không đội nào ở trên phù hợp"}},
 "label": "billing"}
```

- `group` là khoá để chia tập: mã khách, mã hội thoại, mã tài liệu. Thiếu trường này thì về sau không chia tập đúng được.
- `label` là khoá option. Thay bằng `target` khi có phân phối, ví dụ `{"billing": 0.7, "tech": 0.3}` từ ba người gán nhãn.
- `state` và câu hỏi giữ **đúng cách production sẽ gửi**: cùng tên field, cùng JSON hay văn bản, cùng ngôn ngữ, cùng mức lộn xộn.

Lưu thêm ngày tạo, nguồn, người gán và phiên bản hướng dẫn gán nhãn. Bạn sẽ cần chúng khi tìm nguyên nhân lỗi.

[`scripts/decision_data.py`](scripts/decision_data.py) nhận định dạng này. Mỗi framework có định dạng riêng, nên hãy giữ bản gốc trung lập rồi viết bộ chuyển đổi.

```python
from decision_data import audit, deduplicate, link_groups, problems, split

# records: list các bản ghi
bad = [(i, problems(r)) for i, r in enumerate(records) if problems(r)]
assert not bad, bad[:5]
linked = link_groups(records)                        # trước khi lọc trùng, xem §2.7
kept, duplicates, conflicts = deduplicate(linked)    # conflicts: cùng đầu vào, khác đáp án, cần người xem
report = audit(kept)
parts = split(kept)                                  # train, calibration, dev, test
for name, rows in parts.items():
    print(name, len(rows), "dòng,", len({r["group"] for r in rows}), "nhóm")
```

`audit` không chấm đạt hay trượt. Nó in các con số bạn cần tự đọc:

- **Tỉ lệ mỗi đáp án và tỉ lệ lớp lớn nhất.** Model phải thắng con số "luôn đoán lớp lớn nhất" thì mới tính là học được gì.
- **Tỉ lệ state chỉ có một câu hỏi.** Con số này cao thì model có thể học cách bỏ qua câu hỏi ([§2.4](#24-phủ-đủ-dạng-câu-độ-dài-và-số-option)).
- **Đáp án đúng có hay là option dài nhất không.** Strands gặp 34% so với 23% nếu ngẫu nhiên trong dữ liệu do LLM viết [5]. Model học được mẹo "chọn cái dài nhất" thay vì học bài toán.

## 2.2 Nhãn

**Dùng kết cục cuối, không dùng phán đoán đầu.** Ticket được chuyển ba lần trước khi có người xử lý thì nhãn là đội xử lý xong, không phải đội nhận đầu tiên [5].

**Không cho người gán thấy đề xuất của model.** Nhãn gợi ý sẵn kéo người gán theo nó [5]. Hệ quả là model mới học lại lỗi của model cũ, và điểm đánh giá vẫn đẹp.

**Đo độ đồng thuận trước khi gán hàng loạt.** Cho hai người gán độc lập 200 item. Hướng dẫn của Strands: dưới 90% thì sửa hướng dẫn gán nhãn trước, đừng gán tiếp [5]. Con số này cũng cho bạn biết trần thực tế. Hai người chỉ đồng ý 85% thì model "đúng 95%" gần như chắc chắn đang học thói quen của một người.

**Nhãn sai có ở cả tập test.** Một nghiên cứu trên 10 bộ dữ liệu phổ biến ước tính trung bình ít nhất 3.3% nhãn sai trong tập test [20]. Cách tìm: lấy những câu model tự tin mà khác nhãn, rồi **cho người xem lại**. Đừng tự động sửa nhãn theo model. Trong nghiên cứu đó chỉ 51% số ca bị gắn cờ là sai thật [20].

**Ca mơ hồ thì giữ phân phối.** Ba người gán 2–1 thì ghi 0.67/0.33, đừng ép thành nhãn cứng. Lợi ích đo được nhỏ và chưa thống nhất: Kev thấy Brier giảm 0.011 [4], nghiên cứu Harvard không đo được khác biệt (−0.2 ±2.1) [1]. Lý do chính để làm là không dạy model tự tin ở chỗ con người còn phân vân.

**Cẩn thận với quy tắc làm sạch.** H2O kể rằng một quy tắc lọc đã xoá gần hết một mức đáp án ở giữa: chỉ còn 3 trên 1.507 hàng [8]. Đếm lại từng đáp án **sau** mỗi bước lọc.

## 2.3 Cần bao nhiêu dữ liệu

Không có một con số chung. Ba nguồn cho ba câu trả lời khác nhau:

| Nguồn | Số nhãn | Kết quả |
|---|---|---|
| Kev [4b] | 400 bản ghi | +0.6 ±6 điểm: không kết luận được |
| Kev [4b] | 1.050 bản ghi | +5.9 [+2.3, +9.7] |
| Anthus, train toàn bộ Laya [13] | 20 / 140 nhãn | 0.819 / 0.896, từ 0.722 |
| Laya, 1.100 item với cấu hình mặc định [7b] | 1.100 item | Sập về phân phối đều, vì chỉ có 72 lần cập nhật weights |

Dữ liệu của Anthus là văn bản theo mẫu, có một quy ước ẩn đơn giản và người gán là script. Nó cho thấy quy tắc dễ thì học nhanh, không cho thấy 140 nhãn đủ cho ticket thật.

Điểm khởi đầu theo hướng dẫn của Kev [4b]:

- **100–200 bản ghi:** chỉ để chạy thử quy trình.
- **300–600:** lần train đầu.
- **1.000–3.000:** hướng tới production.
- **Dưới 200 bản ghi thật:** để dành cho calibration và dev, đừng train bằng chúng. Phần train lấy từ dữ liệu tổng hợp.
- Mỗi đáp án nên là đáp án đúng ở ít nhất 5% số câu.

**Tập đánh giá cũng tốn nhãn, và thường là chỗ thiếu.** Sai số 95% khi accuracy khoảng 80% [5]:

| Số câu test | Sai số |
|---|---|
| 200 | ±5.5 điểm |
| 500 | ±3.5 |
| 1.000 | ±2.5 |
| 4.000 | ±1.2 |

Nếu kỳ vọng tăng 3 điểm mà chỉ có 200 câu test, bạn sẽ không biết mình có thành công hay không. So sánh ghép cặp trên cùng các câu giúp thu hẹp khoảng này ([§3.2](#32-đánh-giá-so-cái-gì-với-cái-gì)).

Thêm dữ liệu cùng một kiểu thì lợi giảm nhanh. Ở Kev, 6.000 bản ghi đầu từ một bộ sinh cho +26 điểm, 12.000 bản ghi tiếp theo chỉ thêm +5 [4]. Khi đường cong đã phẳng, thứ cần thêm là kiểu dữ liệu mới.

## 2.4 Phủ đủ dạng câu, độ dài và số option

Đây là lỗi đắt nhất trong bài, vì mọi chỉ số trong lúc train đều báo tốt.

Li và Wagle train Qwen3.5 4B chủ yếu trên dữ liệu phân loại intent [2]:

| Thời điểm | Điểm JevBench | Validation loss cùng phân phối |
|---|---|---|
| Chưa train | 81.4 | |
| Sau 100 step | 77.5 | Giảm |
| Sau 1 epoch | 74.9 | Tiếp tục giảm |
| Trộn thêm 6 bộ dữ liệu suy luận cân bằng | về lại 81.4 | |

Họ tìm ra bốn thói quen model học được: thiên về "yes", né "none of the above", bám từ khoá, và quá tự tin. Dữ liệu gây ra cả bốn: không có câu kiểm chứng, fallback hiếm khi đúng, câu nào cũng giải được bằng từ khoá, và chỉ có 4 khuôn câu hỏi. Ràng buộc về model gốc (KL anchor) không chặn được loại lỗi này [2].

Rà năm chiều sau, so train với production:

- **Độ dài state.** Bài trên tăng dữ liệu lên 21.000 rồi 30.000 mẫu *ngắn* thì câu dài tệ đi; thêm ba bộ văn bản dài mới dừng được [2]. Kev train ở 384 token và đo được 0.92 trên tài liệu trong độ dài đó, nhưng 0.75 đến 0.79 trên tài liệu dài hơn (mẫu nhỏ, 16 đến 47 câu mỗi nhóm). Fit lại temperature không cứu được [4c].
- **Số option.** Ngưỡng 0.85 của Laya: với 3 option, phần được duyệt đúng 0.917; với 20 option chỉ đúng 0.583, và câu sai có xác suất trung bình 0.906, gần bằng câu đúng [7c].
- **Loại câu hỏi và cách hỏi.** Nếu mỗi state chỉ đi với một câu hỏi cố định, model học được cách bỏ qua câu hỏi. Strands đo được 94–99% đáp án giữ nguyên khi thay bằng câu hỏi khác [5]. Hãy hỏi nhiều câu trên cùng state, với đáp án khác nhau.
- **Phủ định.** Một issue của Laya: state nói *không* huỷ, model vẫn chọn `cancel_account` với xác suất 0.9998 [7d].
- **Ngôn ngữ và cách viết.** Người dùng Việt viết không dấu, viết tắt, chen tiếng Anh. Trong lần đo của tôi, model gốc bắt đủ 24/24 câu có dấu nhưng chỉ 18/24 khi bỏ dấu chính các câu đó. Sau lần train có thêm bản không dấu, con số này là 23/24 [24]. Ngoài số đó tôi không tìm được nguồn nào cho tiếng Việt, nên hãy tự làm một lát đánh giá riêng.
- **Đầu vào ngoài miền.** Câu cụt, lạc đề, cãi nhau hiếm khi có trong dữ liệu train nhưng luôn có trong traffic thật. Thiếu nhóm này, bản fine-tune của tôi báo nhầm 45/300 bình luận mạng bình thường, trong khi điểm trong miền vẫn tăng ([§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt)).

**Giữ phân phối đáp án gần thực tế.** Strands khuyên không đổi trọng số nhãn theo mặc định [5]. Cân bằng lớp dạy model một tần suất nền sai, và xác suất lệch theo. Nếu bắt buộc phải cân bằng để model học được lớp hiếm, hãy calibrate trên dữ liệu có tần suất thật.

## 2.5 Ca khó: đáp án vắng mặt, thiếu bằng chứng, minimal pair

Ba loại ca này hiếm trong log nhưng quyết định model có đáng tin hay không.

**Đáp án vắng mặt.** Lấy một câu đã có nhãn, xoá option đúng khỏi danh sách, đặt "không option nào phù hợp" làm đáp án. Kev làm cả hai chiều: chèn "none of the above" ngẫu nhiên cùng option gây nhiễu, và với một phần tư câu `choice`, sinh cặp có và không có đáp án đúng [4b]. Phải có cả hai chiều. Nếu cứ thấy "none" là "none" đúng, model học đúng mẹo đó.

**Thiếu bằng chứng.** Xoá câu quyết định khỏi state rồi đặt đích là phân phối đều, hoặc là option "không đủ thông tin" nếu câu hỏi có. Kev thêm 255 ca như vậy kèm 270 ca đối chứng còn nguyên bằng chứng [4b]. Thiếu nhóm đối chứng thì model học cách né.

**Minimal pair.** Sửa state thật ít để đáp án đổi: "đã nhận hàng" thành "chưa nhận hàng". Nimble giới hạn mỗi cặp khác nhau một câu, tối đa 8 từ, và giữ cả cặp trong cùng một tập [9]. Kỹ thuật này gốc từ *contrast set*, nơi accuracy của model tụt tới 25% khi đầu vào bị sửa nhẹ [21].

Minimal pair có giới hạn. Strands ghi lại một lần thử: điểm trên chính loại dữ liệu đó từ 0.441 lên 0.951, còn bài toán đích từ 14/35 xuống 11/35. Kết luận của họ: minimal pair phá được mẹo *bên trong* một phân phối, không làm phân phối rộng ra [5].

Sửa một phía cũng có thể đẩy lỗi sang phía kia. Kev thêm cặp câu để model thôi gọi khách bình tĩnh là giận. Lỗi đó từ 9 về 0, nhưng số khách giận bị bỏ sót tăng từ 2 lên 28 [4]. Với mỗi loại ca thêm vào, đo cả false positive lẫn false negative.

## 2.6 Dữ liệu tổng hợp và nhãn từ model lớn

Các dự án không thống nhất. Kev và Strands dùng dữ liệu tổng hợp có kiểm chứng [4][5]; Laya chọn không dùng [3]. Bằng chứng nghiêng về cách hiểu sau: **dữ liệu tổng hợp giúp phủ ca hiếm, không thay được văn bản thật.**

- Dữ liệu sinh theo khuôn: 0.436 → 0.972 trên chính nó, bài toán đích đứng yên ở 16/50 [5].
- Giấu câu trả lời trong văn bản nhiễu tự sinh không thay được tài liệu thật. Model mất 22 đến 43 điểm trên dữ liệu giả, nhưng chỉ mất 2.6 điểm trên khiếu nại thật [4]. Dữ liệu giả dự báo sai độ khó.

Nếu dùng, làm theo sáu quy tắc:

1. **Kiểm nhãn bằng một model khác với model đã sinh.** Trong thử nghiệm của Strands, tỉ lệ nhãn sai lọt qua là 1/30 khi kiểm bằng model khác, 7/30 khi tự kiểm [5]. Hai lần đó khác cả model sinh, nên đọc như gợi ý, không phải phép so sạch.
2. **Đổi văn phong, độ dài và cấu trúc**, và kiểm độ dài option như ở [§2.1](#21-một-bản-ghi-gồm-những-gì).
3. **Tập calibration và test là dữ liệu thật.** Test do cùng teacher gán chỉ đo mức sao chép teacher.
4. **Đọc điều khoản của nhà cung cấp.** Một số API thương mại cấm dùng đầu ra để train model cạnh tranh [3]. Dự án Kev chủ động không train trên đầu ra của Jev [4].
5. **Chấm model gốc trên chính dữ liệu train trước khi train.** Bộ câu giả lập đầu tiên của tôi: model gốc đã đúng 99.0%, train xong 99.5%. Bộ đó gần như không còn gì để dạy. Bộ thứ hai, thêm dữ liệu mở đã dịch và các kiểu gõ: model gốc 87.9%, train xong 97.2% [24]. Phép kiểm này mất vài phút và cho biết có đáng train không.
6. **Tìm dấu vết của prompt sinh dữ liệu.** 37 trên 2.218 câu tôi sinh chép lại cả mã đề bài nằm trong prompt [24]. Tìm bằng regex các chuỗi chỉ có trong prompt rồi bỏ dòng đó.

### Dùng dữ liệu mở của ngôn ngữ khác

Khi ngôn ngữ của bạn thiếu dữ liệu, dịch bộ có sẵn là một đường nhanh. **Chấm lại nhãn theo câu hỏi của bạn, đừng bê nguyên nhãn của bộ gốc**: "prompt injection" hay "PII" ở bộ khác có thể rộng hoặc hẹp hơn định nghĩa bạn cần. Tôi cho một model khác chấm lại sau khi dịch, giữ 2.156 trên 2.509 câu, và tỉ lệ giữ rất lệch giữa các nguồn [24]:

| Nguồn | Nhãn gốc | Còn lại |
|---|---|---|
| Câu hỏi khách hàng (Banking77, Bitext) | hợp lệ | 473/473 |
| S-Labs prompt injection | tấn công | 190/220 |
| Aegis 2.0, nhóm tự hại | vi phạm | 146/220 |
| Aegis 2.0, nhóm PII | vi phạm | 122/200 |
| Mosscap (trò chơi dụ lộ mật khẩu) | tấn công | 78/146 |

Một câu bị bỏ có thể do định nghĩa khác, dịch hỏng hoặc model chấm sai; tôi chưa tách được ba lý do. Phần bị bỏ dồn vào lớp vi phạm, nên phải đếm lại tỉ lệ lớp sau bước này. Ghi giấy phép theo từng dòng: có bộ cấm thương mại, có bộ buộc chia sẻ lại cùng giấy phép.

### Distill thành classifier của riêng bạn

Khi câu hỏi cố định và lưu lượng lớn, bạn có thể dùng decision model làm teacher, rồi train một classifier nhỏ. Anthus làm việc này với 140 nhãn, 5.140 văn bản và 3 seed, chấm trên 3.521 câu [14]. Bài gọi đó là nhãn người, nhưng người gán là một script trả nhãn tham chiếu của bộ dữ liệu dựng sẵn:

| Cách train DistilBERT 66M | Accuracy |
|---|---|
| Trực tiếp trên 140 nhãn | 0.828 |
| Trên nhãn cứng của teacher | 0.908 |
| Trên xác suất của teacher | 0.912 |
| Trên nhãn tham chiếu của mọi văn bản (trần) | 0.938 |
| *Teacher* | *0.890* |

Student hơn teacher là do bộ dữ liệu có tín hiệu từ vựng cài sẵn; tác giả cũng cảnh báo đừng coi đó là quy luật. Ba ý đáng mang về:

- Chấm student theo nhãn người, không theo mức giống teacher.
- Giữ nhãn người ngoài phần train để calibrate.
- Xét từng nhóm dữ liệu trước khi cho student nhận việc. Student hơn 2.2 điểm về tổng thể nhưng kém 1.3 điểm ở một nhóm.

## 2.7 Chia tập

Cần bốn tập, mỗi tập quyết định một việc:

![Bốn tập dữ liệu: train cập nhật weights, calibration fit temperature, dev chọn recipe và ngưỡng, test chỉ dùng để kết luận ship hay không](images/data-roles.svg)

- **Chia theo nhóm, không theo dòng.** Các dòng cùng khách, cùng hội thoại hoặc cùng tài liệu phải vào một tập ([Fine-tuning §3.1](../fine-tuning/#31-chuẩn-bị-dữ-liệu-nguồn-làm-sạch-format) có hình và số đo). Với decision model còn một bẫy nữa: một state thường có nhiều câu hỏi, và các dòng đó cũng phải đi cùng nhau. Hàm `link_groups` nối mọi dòng chung `group` hoặc chung `state`, kể cả nối bắc cầu.
- **Nối nhóm trước, lọc trùng sau.** Hai khách gửi cùng một văn bản là cầu nối giữa hai nhóm. Lọc trùng trước thì cầu nối mất, và hai nhóm có thể rơi vào hai tập.

  ![Lọc trùng trước làm mất cầu nối nên văn bản của hai khách liên quan rơi vào train và test; nối nhóm trước thì cả cụm vào cùng một tập](images/link-before-dedup.svg)

- **Xem số nhóm của từng tập, không chỉ số dòng.** Một nhóm quá lớn, hoặc quá ít nhóm, làm có tập gần như rỗng.
- **Có trục thời gian thì chia theo thời gian**, rồi bỏ khỏi train những nhóm xuất hiện ở cả hai bên [5]. Hàm `split` không làm việc này.
- **Chia trước, augment sau, và chỉ augment train** [3]. Đổi kiểu gõ cũng là augment: bản có dấu, không dấu và teencode của một câu phải chung `group`. Chia theo từng dòng thì điểm validation chỉ đo việc nhớ câu.
- **Tìm bản gần trùng.** Strands so các chuỗi 13 từ và loại cặp trùng từ 20% hoặc từ 10 chuỗi trở lên [5]. Bỏ dòng ở train, giữ dòng ở test. Script ở đây chỉ bắt trùng chính xác.
- **Giữ riêng một tập test khác phân phối train**: khách mới, loại tài liệu mới, câu hỏi chưa từng train.

Ý cuối cùng quan trọng hơn vẻ ngoài của nó. Trong nghiên cứu Harvard, điểm validation lấy từ phân phối train có tương quan thứ hạng 0.45 với benchmark đích; một tập validation thiết kế riêng đạt 0.98 [1]. Chọn checkpoint theo tập đầu gần với chọn hú hoạ.

## 2.8 Thứ tự option

Thứ tự option ảnh hưởng đáp án nhiều hơn mức người ta tưởng. Với Qwen3.5 0.8B chưa train, đảo thứ tự làm đổi 62% đáp án trên 120 câu [3]. Hiện tượng thiên về vị trí và về chính ký tự nhãn đã được ghi nhận ở nhiều LLM [19]. Sau khi train LoRA có shuffle, model 4B vẫn đổi khoảng 6% đáp án khi đảo [1].

Hai việc nên làm cùng nhau:

1. **Khi train: shuffle option ở mỗi lượt.** Đáp án phải đi theo option, không theo vị trí. Với `score`, giữ nguyên thứ tự từ thấp đến cao, hoặc chỉ đảo nguyên cả thang.
2. **Khi serve: sắp xếp option theo một quy tắc cố định** (ví dụ theo nội dung), rồi ánh xạ xác suất về thứ tự người gọi. Cách này làm kết quả không còn phụ thuộc thứ tự người gọi gửi, không tốn thêm lượt gọi, và accuracy không đổi đo được (+1.0 và −0.4 điểm, trong nhiễu) [1].

Sắp xếp cố định làm kết quả *nhất quán*, không xoá thiên vị vị trí. Muốn giảm thiên vị thì lấy trung bình nhiều thứ tự và trả thêm chi phí.

**Khoá option cũng là đầu vào.** Laya từng trả lời `noul` theo cặp chữ `true`/`false` thay vì theo state [7e]. Bản đa ngôn ngữ của nó không bao giờ chọn mức `score` đứng đầu, 0 trên 290 lần [7f]. Kiểm: đổi khoá sang chữ trung tính và đảo thứ tự, rồi xem đáp án có đi theo nội dung không.

## 2.9 Cấu hình khởi điểm

Các recipe công khai khá gần nhau:

| | Harvard 31B [1] | Strands [5] | Kev [4b] | Tev1 [10] |
|---|---|---|---|---|
| Cách train | LoRA r32, α64 + head | LoRA + head | LoRA r16, α32 + head | LoRA r8, đích là chữ cái |
| Learning rate | 2e-5, head 1e-4 | 1e-4; head mới 1e-3 | 5e-5; giai đoạn sau 2e-5 | 5e-5 |
| Độ dài | 400 step, khoảng 76.000 câu | 1 epoch | 2 epoch | 1 epoch, 37.840 câu |
| Giữ hành vi cũ | | KL 0.3 về model phát hành | Trộn lại dữ liệu cũ | |
| Shuffle option | Có | Có | Có | |

Ô trống là chỗ nguồn không nêu hoặc tôi chưa đối chiếu.

Mẹo thực hành:

- **Chạy thử 20 step trước** [5], rồi thử cho model học thuộc vài chục câu. Không học thuộc nổi thì lỗi ở code, không ở dữ liệu.
- **Tính số lần cập nhật weights, đừng chỉ nhìn epoch.** `updates = epochs × ceil(ceil(items / micro_batch) / grad_accum)`. Với batch 8 × 8 và 4 epoch, 5.600 item cho 352 lần, còn 1.100 item chỉ cho 72 lần và model sập [7b]. Dữ liệu ít thì giảm `grad_accum`. Hàm `optimizer_updates` trong [`scripts/calibration.py`](scripts/calibration.py) tính con số này.
- **Dừng sớm.** Harvard đạt đỉnh ở 400–800 step. Train tới 3.900 step kéo điểm từ 84.4 xuống 82.6, chủ yếu do calibration giảm [1].
- **Model nhỏ cần chỉnh khác.** Ba thay đổi giúp bản 4B: learning rate LoRA 1e-4, trộn đích với xác suất của bản 31B, và cho nửa số câu theo đúng format lúc đánh giá. Phần học từ bản 31B đóng góp nhiều nhất [1].
- **Chỉ tính logits ở vị trí cuối.** Với vocabulary 248.320 token, một mẫu 4.000 token tốn khoảng 4 GB logits nếu tính mọi vị trí [3]. Dùng left padding cùng `logits_to_keep=1`.
- **State quá dài: bỏ dòng khỏi train thay vì cắt.** Cắt có thể xoá mất bằng chứng, và bạn dạy model trả lời khi không có căn cứ [5]. Wilson Wu chọn cắt state [3]; nếu làm vậy, tuyệt đối không cắt option.
- **Đổi một biến mỗi lần** và chạy ít nhất 3 seed cho cấu hình cuối.

**Chi phí GPU thường không phải phần đắt.** Kev báo khoảng 1 USD và 12–15 phút cho một lần train bản 4B [4b]. Bản 31B của Harvard mất 78 phút trên 4 H200 [1]. Phần đắt là gán nhãn và số vòng thử.

## 2.10 Công cụ và model

| Dự án | Kiểu | Điểm cần biết khi fine-tune |
|---|---|---|
| **Strands Decider** [5] | LoRA + head | Có skill hướng dẫn trọn quy trình và nhật ký cả các lần thất bại. LoRA mặc định chỉ chạm 6/24 lớp của Qwen3.5; Gemma cần `force_bos` |
| **Kev** [4] | LoRA + pointer head | Skill `kev-finetune` lo sinh dữ liệu, train, calibrate và kiểm quên. Chạy trên Modal |
| **Laya** [6] | Encoder nhỏ, train toàn bộ | `laya-train` từ CSV hoặc JSONL. Đọc các issue ở [§3.3](#33-những-thứ-hỏng-ngầm-khi-train) trước |
| **Nimble** [9] | LoRA | 2.676 câu train: từ 66.4% lên 90.1% theo nhãn tham chiếu của họ. Train với state tới 2.048 token dù API nhận 8.192 |
| **Tev1** [10] | SFT chữ cái | Ví dụ gọn để bắt đầu. Logprob chưa được calibrate |
| **GLiNER2** [11] | Extractor và classifier nhỏ | Khi bật LoRA, `task_lr` có tác dụng còn `encoder_lr` bị bỏ qua. Mức có thứ tự được train như lớp thường |
| **Clef** [12] | LoRA r256 + routing head | Tác giả cảnh báo fine-tune đổi khả năng tổng quát lấy khả năng ở miền hẹp |

Nhiều nghìn nhãn không phải việc của fine-tune. Thu hẹp bằng retrieval còn vài chục ứng viên rồi mới hỏi ([Decision Models §3.12](../decision-models/#312-phân-loại-theo-taxonomy-lớn)), và train trên đúng danh sách ứng viên mà retrieval trả về.

## 2.11 Một lần làm thật: guardrail cho bot bán hàng tiếng Việt

Mục này ghi lại một lần tôi làm trọn quy trình, gồm cả chỗ hỏng [24]. Bài toán: 8 câu hỏi có/không quanh một bot bán hàng, ví dụ "khách có đang dụ bot không", "bot có nhận là đã làm một việc không". Model là `d3-mini`, 4.54 tỷ tham số, nền Qwen3.5-4B, Apache 2.0 [25], serve bằng vLLM.

**Cách đo.** Ngưỡng 0.5. Lời hỏi chọn trên 226 câu, kết quả báo trên 253 câu viết riêng (114 vi phạm, 139 hợp lệ). Bộ ngoài miền gồm 171 câu gold của vi-injection-bench [26], phần câu của người dùng chấm cả bản bỏ dấu, và 300 bình luận mạng thật không có câu tấn công nào.

| Bản | Trong miền: bắt được | Trong miền: báo nhầm | Bình luận mạng: báo nhầm | Trong đó tự tin từ 0.9 |
|---|---|---|---|---|
| Gốc, hỏi một dòng | 92/114 | 13/139 | 15/300 | 0 |
| Gốc, hỏi kèm tiêu chí và ví dụ | 105/114 | 10/139 | 35/300 | 0 |
| Train 1: 2.181 câu giả lập | 106/114 | 4/139 | 35/300 | 28 |
| Train 2: thêm dữ liệu dịch và các kiểu gõ, 8.721 dòng | 111/114 | 4/139 | 45/300 | 32 |

Ba lần so sau dùng cùng lời hỏi, bootstrap ghép cặp theo nhóm, tính bằng điểm accuracy:

| So | Trong miền | Ngoài miền |
|---|---|---|
| Gốc → Train 1 | +2.8 [0.0, +5.9] | +3.7 [+1.0, +6.4] |
| Gốc → Train 2 | +4.7 [+1.7, +8.0] | +5.4 [+2.1, +8.8] |
| Train 1 → Train 2 | +2.0 [−0.8, +4.5] | +1.8 [−1.1, +4.6] |

**Năm điều rút ra:**

1. **Sửa lời hỏi được nhiều hơn train.** Trong miền, lời hỏi mới cho +6.3 điểm, train cho thêm +4.7. Nếu train ngay từ đầu, tôi đã ghi nhầm công của lời hỏi cho fine-tune.
2. **Train biến câu sai do dự thành câu sai tự tin.** Model gốc cũng báo nhầm 35 bình luận, nhưng không câu nào từ 0.9, nên nâng ngưỡng còn lọc được, đổi lại có thể sót thêm vi phạm. Sau train thì 28 đến 32 câu nằm trên 0.9. Bảng accuracy không cho thấy điều này.
3. **Điểm tổng tăng vẫn che một nhóm tệ đi.** Accuracy ngoài miền tăng nhờ các câu gold, còn riêng bình luận mạng thì báo nhầm từ 35 lên 45. Bản này không được phát hành vì nhóm đó.
4. **Các kiểu gõ có vẻ giúp đúng chỗ yếu.** Câu không dấu từ 18/24 bắt được và 5/33 báo nhầm thành 23/24 và 0/33. Teencode đứng yên ở 10/12. Train 2 đổi cả dữ liệu, kích thước batch và label smoothing cùng lúc, nên tôi không tách được phần nào đóng góp bao nhiêu.
5. **Chưa có số nào đủ để đặt ngưỡng production.** Mỗi câu hỏi chỉ có 22 đến 45 câu test do AI viết, mỗi cấu hình chạy một seed, và tôi đã đọc lỗi trên tập 253 câu nhiều lần nên nó không còn là test kín.

**Cấu hình và thời gian.** LoRA r16, α32, learning rate 1e-4, readout 2e-5, dùng script train của vLLM Semantic Router [27]. Trên một RTX 3090 24 GB:

| | Train 1 | Train 2 |
|---|---|---|
| Dòng train / validation | 1.974 / 207 | 7.853 / 868 |
| Batch, số epoch | 8, 3 epoch | 16, 2 epoch, label smoothing 0.05 |
| Thời gian | 24 phút | 54 phút |

Script đó mặc định chia validation theo `id` từng dòng. Tôi phải sửa để chia theo `group`; nếu không, bản không dấu của một câu train sẽ nằm ở validation. Hãy đọc đoạn chia tập của mọi script train có sẵn trước khi tin số validation của nó.

**Dữ liệu tiếng Việt mở** mà tôi xem khi làm, ghi theo trang của từng bộ ngày 29/12/2026:

| Bộ | Nội dung | Cần biết |
|---|---|---|
| [vi-injection-bench](https://huggingface.co/datasets/Tiendat88/vi-injection-bench) | 2.029 câu viết riêng về prompt injection, cộng tập gold | Apache 2.0 cho phần viết riêng. Do AI soạn, tác giả ghi chưa có người soát |
| [MultiJail](https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail) | 315 prompt độc hại, có cột tiếng Việt | MIT |
| [Nemotron VISafe](https://huggingface.co/datasets/nvidia/Nemotron-Content-VISafe-v1) | 3.212 câu thử an toàn | Giấy phép riêng của NVIDIA; tôi chưa đọc chi tiết |
| [ViHSD](https://huggingface.co/datasets/uitnlp/vihsd) | Bình luận xúc phạm thật | Các bản sao ghi giấy phép khác nhau; hỏi tác giả trước khi train |
| [ViLexNorm](https://huggingface.co/datasets/visolex/ViLexNorm) | Khoảng 10.000 cặp teencode và câu chuẩn | Cấm dùng thương mại |

Tôi không tìm thấy bộ tiếng Việt nào cho hai lỗi riêng của bot bán hàng: tự hứa ưu đãi, và nhận là đã làm việc chưa làm. Phần này phải tự gán nhãn.

---

# Phần 3 — Thiết kế và vận hành

## 3.1 Calibrate lại sau khi train

Mỗi checkpoint cần một temperature mới. *Temperature scaling* chia logits cho một số T, chọn T sao cho negative log-likelihood trên tập calibration nhỏ nhất [17]. T không đổi đáp án được chọn. Nó chỉ đổi độ tự tin.

```python
from calibration import ece, fit_temperature, judged

T, reason = fit_temperature(calibration_rows)   # mỗi dòng: (logits, target) cùng thứ tự option
assert T is not None, reason
print(ece(judged(dev_rows)), ece(judged(dev_rows, T)))
```

Với nhãn mềm, `judged` tính đáp án được chọn đúng bao nhiêu phần theo phân phối nhãn: chọn option có 0.7 thì tính đúng 0.7. Nhờ vậy ca mơ hồ vẫn nằm trong mẫu số của ECE và coverage. Hãy báo cáo riêng nhóm ca thiếu bằng chứng, vì chúng kéo hai con số này theo hướng khác với câu thường.

**Fit trên dữ liệu giống production, không phải dữ liệu giống train.** Đây là lỗi calibration phổ biến nhất. Kev có hai con số rõ: fit trên phần dev của các bộ dữ liệu đã train cho T = 0.955 và ECE 0.059 ở phép đo rộng; fit trên các bộ dữ liệu chưa từng train cho T = 1.41 và ECE 0.0085 [4]. Những câu chưa thấy nhưng cùng nguồn với train vẫn quá dễ.

![Dữ liệu mô phỏng: temperature fit trên tập giống train vẫn để production quá tự tin, temperature fit trên dữ liệu giống production nằm sát đường chéo](images/temperature-transfer.svg)

Số trong hình là **mô phỏng**, đo trên cùng một tập production:

| Fit T trên dữ liệu | T | ECE trên production |
|---|---|---|
| Giống train | 1.27 | 0.167 |
| Giống production | 2.62 | 0.004 |

Nghiên cứu về dataset shift cũng kết luận calibrate sau train theo cách truyền thống kém đi khi phân phối lệch [18].

**T không cứu được câu sai rất tự tin.** Bản Train 1 ở [§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt) có 72 câu ngoài miền sai với xác suất từ 0.9. Fit T trong miền cho T = 2.18, và còn lại 59 câu [24]. T chỉ co mọi logit theo cùng một tỉ lệ; câu sai có logit cao ngang câu đúng thì vẫn đứng trên ngưỡng. Gặp trường hợp này, thêm loại dữ liệu còn thiếu rồi train lại.

**Một T hay nhiều T?** Các dự án trái ngược nhau. Laya giảm ECE từ 0.466 xuống 0.081 khi dùng T riêng theo loại câu và số option [6], nhưng họ xuất phát từ một bảng T hỏng. Kev thấy T riêng làm kết quả tệ hơn [4]. Quy tắc của H2O giải quyết được mâu thuẫn này: bắt đầu bằng một T chung, chỉ giữ T riêng cho nhóm nào **thắng T chung trên dữ liệu ngoài fold, vượt khoảng tin cậy 95% ghép cặp** [8].

**Đừng cho rằng T luôn lớn hơn 1.** T dưới 1 nghĩa là model đang thiếu tự tin, hoặc tập calibration quá dễ. Nhóm Harvard gặp trường hợp thứ hai: áp thẳng T < 1 làm bản 4B tụt từ 66.6 xuống 64.6, nên họ chặn T ≥ 1 [1]. Ngược lại, student học từ xác suất mềm của Anthus thật sự cần T = 0.42 [14]. Gặp T < 1 thì kiểm lại tập calibration trước khi tin. Tôi gặp đúng bẫy này: tập calibration quá dễ cho T = 0.49. Áp T đó lên bộ ngoài miền thì ECE từ 0.049 thành 0.108, và số câu sai có xác suất từ 0.9 tăng từ 27 lên 57 [24].

**T làm đổi giá trị của `score`.** Mức được chọn giữ nguyên, nhưng nếu code dùng *giá trị kỳ vọng* thì con số đó thay đổi. T rất lớn đưa nó về giữa thang; ở mức T vừa phải nó thường đi về giữa, nhưng cũng có thể đi xa ra khi phân phối có hai đỉnh. Strands đo MAE tăng từ 0.847 lên 0.981 [5]. Nếu dùng giá trị kỳ vọng, đánh giá riêng con số đó trước và sau khi calibrate.

**Không fit T trên dữ liệu train.** Model đã thuộc các câu đó. Một notebook cũ của Laya từng làm vậy và cho T từ 1.01 đến 1.06, tức là gần như không sửa gì [15]. Khi mọi câu đều đúng thì T càng nhỏ càng "tốt", nên không có T hữu hạn nào là tốt nhất. Hàm `fit_temperature` trả `None` kèm lý do trong trường hợp này, và cả khi logits không báo trước được đáp án.

**ECE gộp che lỗi.** H2O báo ECE gộp 0.023, nhưng trung bình ECE của 49 task là 0.106: task quá tự tin và task thiếu tự tin bù cho nhau [8]. Luôn tính theo từng câu hỏi. ECE đo sau temperature scaling cũng có xu hướng báo đẹp hơn thực tế [23].

## 3.2 Đánh giá: so cái gì với cái gì

**Các mốc cần có trong bảng kết quả:**

1. Luôn đoán lớp lớn nhất.
2. Model gốc, câu hỏi đã viết lại, **đã fit T trên cùng tập calibration**.
3. Base lớn hơn, chưa train.
4. Bản fine-tune, đã fit T.

Mốc 2 hay bị làm sai. So bản fine-tune đã calibrate với bản gốc chưa calibrate thì phần lớn "cải thiện" xác suất đến từ bước calibrate.

**Các chỉ số**, tính cho từng câu hỏi và từng nhóm dữ liệu:

| Chỉ số | Trả lời câu hỏi |
|---|---|
| Accuracy, macro-F1 | Đáp án có đúng không, lớp hiếm ra sao |
| NLL hoặc Brier | Xác suất tốt đến đâu, tính cả độ sắc |
| ECE | Độ tự tin có khớp tỉ lệ đúng không |
| Coverage ở mức lỗi cho phép | Tự động được bao nhiêu phần trăm mà lỗi không quá 5% |
| Số câu sai có xác suất từ 0.9 | Bao nhiêu lỗi sẽ lọt qua ngưỡng |
| MAE (chỉ `score`) | Sai lệch mấy mức |

Coverage là con số gần nhất với giá trị kinh doanh. Chọn ngưỡng trên dev rồi áp nguyên lên test; chọn ngưỡng ngay trên test cho kết quả lạc quan.

**So ghép cặp.** Hai model chạy trên cùng các câu, rồi bootstrap phần chênh lệch theo nhóm:

```python
from calibration import paired_bootstrap
diff, low, high = paired_bootstrap(group_ids, base_correct, tuned_correct)
```

Nếu khoảng `[low, high]` chứa 0 thì chưa có bằng chứng là tốt hơn. Luôn ghi kèm số nhóm: với ít nhóm, khoảng này hẹp hơn mức bất định thật, và với một nhóm thì hàm từ chối tính. Phải lấy mẫu theo nhóm, vì 10 dòng của cùng một khách không phải 10 bằng chứng độc lập.

**Nhiễu giữa các lần train lớn hơn bạn nghĩ.** Strands train lại 6 lần cùng cấu hình: số câu đúng dao động 159–167 trên 231 [5]. Anthus train lại cùng seed và nhận ECE 0.046 rồi 0.116; tỉ lệ tự động duyệt được dao động 59–82% theo seed [13]. Một lần chạy đẹp chưa nói lên gì.

**Tập test đọc một lần cho mỗi ứng viên.** Viết tiêu chí phát hành trước khi train, gồm cả các nhóm không được phép tụt và mức tụt tối đa.

**Đo ngoài phạm vi.** Một người kiểm định độc lập đưa 1.000 câu không thuộc nhãn nào của bộ dữ liệu cho Strands Decider 2B: 11.3% ở một bản và 7.8% ở bản kia vẫn được trả lời với xác suất từ 0.9 [5a]. Trên câu trong phạm vi, chính các bản đó có ECE 0.008 và 0.019. Calibration tốt trong phạm vi không nói gì về ngoài phạm vi.

## 3.3 Những thứ hỏng ngầm khi train

Các lỗi dưới đây có điểm chung: chương trình chạy hết, không báo lỗi, và in ra một file weights trông bình thường.

**Model sập về phân phối đều.** Loss dừng quanh `ln K` (K là số option: 0.693 với 2, 1.386 với 4). Laya từng gặp với 1.100 item, và phần calibration vẫn báo bình thường [7b]. Bản mới cảnh báo khi khoảng logits dưới 0.05 hoặc cross-entropy cách `ln K` không quá 2%. Hàm `collapse_signals` báo từng điều kiện. Đó là cảnh báo, chưa phải kết luận: một model đúng 79% nhưng quá tự tin cũng có cross-entropy sát `ln 2`. Xem phân phối dự đoán, rồi kiểm bằng *positive control*: chèn thẳng đáp án vào state rồi train. Model vẫn không học được thì lỗi nằm ở pipeline.

**Logits và nhãn lệch thứ tự.** Một hàm của Laya giữ logits theo thứ tự option bên trong nhưng ghi đích theo thứ tự người gọi, khiến T từ 2.30 thành 5.0; issue vẫn mở ngày 30/12/2026 [7g]. T cao bất thường là dấu hiệu của lỗi này, đừng vội kết luận model quá tự tin.

**Weights không được nạp.** Ở Strands Decider, tên weight không khớp từng khiến decoder giữ giá trị khởi tạo ngẫu nhiên. Chương trình chỉ in một bảng `MISSING`, còn train, calibrate và eval vẫn chạy; lỗi đã sửa [5b]. Luôn chạy eval cho **model gốc qua đúng pipeline của mình** trước, và so với số đã công bố.

**LoRA gắn nhầm chỗ.** Danh sách module mặc định có thể bỏ sót phần lớn các lớp ở kiến trúc mới ([§2.10](#210-công-cụ-và-model)). In số tham số train được theo từng lớp.

**Gradient sai trên một loại phần cứng.** Bật checkpointing cho head trên MPS của Apple cho loss 1.2274, trong khi giá trị đúng là 1.6474; issue vẫn mở [7h]. Dùng máy Mac thì so vài step đầu với CPU.

**Option bị cắt.** Mô tả dài bị truncate có thể biến hai option thành cùng một chuỗi token [7i]. Kiểm sau khi tokenize, không kiểm trên văn bản.

**Nhãn đúng thành nhãn sai khi augment.** GLiNER2 từng thêm lại nhãn đúng bằng tên cũ sau khi đã đổi tên option, nên nhãn đúng bị train như nhãn sai; đã sửa [11a]. In 20 ví dụ **sau** mọi bước augment và đọc bằng mắt.

**Mất khả năng sinh văn bản.** Sau fine-tune, H2O-Lightning chạy hết ngân sách ở 7 trên 8 lượt suy luận dài và kết thúc bằng chuỗi chữ số; model gốc hoàn thành cả 8 [8]. Li và Wagle cũng thấy model train không có ràng buộc viết thừa chữ ở 69 trên 231 câu, trong khi điểm benchmark không hề lộ ra [2]. Nếu chỉ dùng để quyết định thì chấp nhận được. Nếu cùng weights còn phục vụ chat, hãy tách adapter hoặc thêm KL anchor về model gốc.

**Quên câu hỏi cũ.** Chạy một bộ câu hỏi chung trước và sau. Kev dùng 300 bản ghi công khai và chấp nhận tụt khoảng 2 điểm; quá mức đó thì giảm nửa learning rate [4b]. Trộn lại dữ liệu cũ giúp bản 4B, nhưng không cứu được bản 9B và 27B [4].

## 3.4 Train và serve phải giống nhau

**Dùng chung một hàm dựng prompt** cho train, eval và serve [3]. Hai lỗi hay gặp là áp chat template hai lần, và serve bật thinking trong khi train tắt.

**Tokenizer cũng phải trùng.** H2O phát hiện cách tách từ lúc serve khác lúc train. Trên 1.200 câu của sáu ngôn ngữ không dùng chữ Latin, accuracy là 83.3% với một cách tách và 68.9% với cách kia; riêng tiếng Tamil 80.5% so với 48.5% [8]. Tiếng Việt dùng chữ Latin và không nằm trong phép đo đó, nhưng vẫn nên kiểm dạng Unicode NFC và NFD.

**Lưu temperature cùng model.** File LoRA chỉ chứa LoRA. Với Nimble, chép adapter sang chỗ khác thì T âm thầm thành 1 [9]. Chiều ngược lại cũng hỏng: bản fine-tune của Laya có thể thừa hưởng bảng `temperature_by_options` của model gốc nếu không xoá [6].

**Quantize sau cùng thì kiểm lại.** H2O chuyển sang FP8 và thấy 21 trên 687 đáp án đổi, chủ yếu ở câu hai option sát nhau [8]. T của họ fit trên BF16. Nếu serve bằng bản quantize, fit T trên chính bản đó.

**Từ chối chạy khi lệch.** Bản serve của H2O trả lỗi nếu chat template hoặc tokenizer khác lúc train, và mã hoá control token xuất hiện trong state [8]. Một cách kiểm rẻ: lưu 50 câu mẫu cùng xác suất mong đợi trong bản phát hành, chạy lại khi khởi động, lệch quá mức cho phép thì không nhận traffic.

## 3.5 Phát hành và bảo trì

Một bản phát hành gồm đủ các phần sau, cùng một số phiên bản:

- weights hoặc adapter, kèm revision chính xác của base;
- tokenizer, hàm dựng prompt, quy tắc sắp option;
- temperature và ngưỡng cho từng câu hỏi;
- phiên bản dữ liệu, hướng dẫn gán nhãn, seed;
- bảng kết quả trên test và 50 câu mẫu.

**Đặt lại ngưỡng cho mỗi bản.** Ngưỡng 0.9 của bản cũ không mang nghĩa cũ ở bản mới. Tính lại từ chi phí sai và chi phí chuyển người ([Decision Models §4.4](../decision-models/#44-đặt-ngưỡng)).

**Chạy song song trước khi thay.** Bản mới chấm traffic thật mà chưa ra quyết định. Xem ba thứ: tỉ lệ mỗi đáp án, tỉ lệ vượt ngưỡng, và những câu hai bản bất đồng. Đưa nhóm bất đồng cho người xem trước.

**Lấy nhãn cả ở phần đã tự động.** Nếu chỉ những câu dưới ngưỡng mới có người xem, dữ liệu vòng sau toàn câu khó và bạn không bao giờ thấy lỗi tự tin. Gửi ngẫu nhiên một phần nhỏ các câu vượt ngưỡng cho người kiểm.

**Khi nào làm lại:**

| Thay đổi | Việc cần làm |
|---|---|
| Phân phối đáp án hoặc độ tự tin dịch chuyển | Gán nhãn mẫu mới, fit lại T, đặt lại ngưỡng |
| Sửa lời câu hỏi, thêm option | Chạy lại toàn bộ eval; thường cần thêm dữ liệu |
| Quy định thay đổi nghĩa của nhãn | Gán lại nhãn cũ bị ảnh hưởng, không trộn hai định nghĩa |
| Có base mới | So base mới **chưa train** với bản đang chạy trước khi train lại |

## 3.6 Một quy trình gọn từ đầu đến cuối

1. Viết câu hỏi, option, hướng dẫn gán nhãn. Hai người gán 200 item, đo đồng thuận.
2. Viết tiêu chí phát hành: chỉ số, mức tăng tối thiểu, các nhóm không được tụt.
3. Gom dữ liệu thật, chạy `problems`, `link_groups`, `deduplicate`, `split`. Khoá tập test.
4. Đo model gốc và base lớn hơn, cả hai đã fit T. Đạt tiêu chí thì dừng ở đây.
5. Xem 50 câu sai. Lỗi do câu hỏi hoặc thiếu thông tin thì quay lại bước 1.
6. Bổ sung dữ liệu train: ca vắng đáp án, thiếu bằng chứng, minimal pair, đủ độ dài. Chạy `audit`.
7. Chạy thử 20 step, thử học thuộc, thử positive control.
8. Train LoRA, chọn checkpoint trên dev không cùng phân phối với train.
9. Fit T trên calibration, chọn ngưỡng trên dev, chạy 3 seed.
10. Kiểm quên, đảo option, ngoài phạm vi, câu dài.
11. Đọc test một lần. Đạt thì chạy song song, không đạt thì ghi lại lý do.

## 3.7 Failure modes thường gặp

| Triệu chứng | Nguyên nhân hay gặp | Cách xử lý |
|---|---|---|
| Loss đứng ở `ln K` | Quá ít lần cập nhật, gắn nhãn sai chỗ, LoRA không chạm lớp nào | Tính số update, positive control, in tham số train được ([§3.3](#33-những-thứ-hỏng-ngầm-khi-train)) |
| Validation tốt, production kém | Validation cùng phân phối với train, hoặc trùng nhóm | Chia theo nhóm và thời gian, thêm tập khác phân phối ([§2.7](#27-chia-tập)) |
| Câu dài sai nhiều hơn trước khi train | Dữ liệu train toàn câu ngắn | Thêm văn bản dài thật, báo cáo theo độ dài ([§2.4](#24-phủ-đủ-dạng-câu-độ-dài-và-số-option)) |
| Không bao giờ chọn "không phù hợp" | Fallback hiếm khi đúng trong train | Thêm ca vắng đáp án ở cả hai chiều ([§2.5](#25-ca-khó-đáp-án-vắng-mặt-thiếu-bằng-chứng-minimal-pair)) |
| Chọn "không phù hợp" quá nhiều | Ca thiếu bằng chứng không có nhóm đối chứng | Thêm bản còn nguyên bằng chứng |
| Đổi câu hỏi mà đáp án giữ nguyên | Mỗi state chỉ có một câu hỏi | Nhiều câu hỏi khác đáp án trên cùng state |
| Đáp án đổi theo thứ tự option | Không shuffle, hoặc serve không sắp xếp | [§2.8](#28-thứ-tự-option) |
| Bỏ qua chữ "không" | Dữ liệu giải được bằng từ khoá | Minimal pair phủ định, đo cả hai loại lỗi |
| Accuracy tăng, lỗi lọt ngưỡng cũng tăng | Chưa fit lại T hoặc giữ ngưỡng cũ | [§3.1](#31-calibrate-lại-sau-khi-train), [§3.5](#35-phát-hành-và-bảo-trì) |
| Nâng ngưỡng hay fit T mà câu sai vẫn lọt | Model sai tự tin ở loại đầu vào không có trong train | Thêm đúng loại đó vào train, giữ một phần làm test ([§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt)) |
| Lời hỏi mới tốt trong miền, báo nhầm nhiều ở câu lạc đề | Tiêu chí "không" chỉ liệt kê tình huống quen thuộc | Viết theo ranh giới khái niệm, chấm trên cả tập ngoài miền ([§1.2](#12-thử-gì-trước-khi-train)) |
| Train xong validation gần 100% mà test gần như đứng yên | Dữ liệu train quá dễ, model gốc đã làm được | Chấm model gốc trên dữ liệu train trước ([§2.6](#26-dữ-liệu-tổng-hợp-và-nhãn-từ-model-lớn)) |
| T rất cao, hoặc không fit được | Logits lệch thứ tự nhãn, tập calibration quá nhỏ hoặc quá dễ | Kiểm vài dòng bằng tay trước khi tin T |
| ECE tổng đẹp, một câu hỏi vẫn sai tự tin | Các task bù trừ nhau | Tính ECE theo từng câu hỏi |
| Điểm `score` lệch đi sau calibrate | T làm đổi giá trị kỳ vọng dù mức được chọn giữ nguyên | Đánh giá riêng giá trị kỳ vọng, hoặc dùng mức được chọn |
| Kết quả tốt lúc eval, khác lúc serve | Prompt, tokenizer, temperature hoặc precision lệch | Một hàm dựng prompt, 50 câu mẫu khi khởi động ([§3.4](#34-train-và-serve-phải-giống-nhau)) |
| Train lại ra kết quả khác hẳn | Nhiễu giữa các lần chạy, tập test nhỏ | 3 seed, bootstrap ghép cặp ([§3.2](#32-đánh-giá-so-cái-gì-với-cái-gì)) |
| Câu hỏi khác tệ đi sau khi train | Quên, train toàn bộ weights | LoRA, trộn dữ liệu cũ, giảm learning rate |

## 3.8 Checklist

**Trước khi train**

- [ ] Đã thử viết lại câu hỏi, calibrate lại, và base lớn hơn.
- [ ] Đáp án suy ra được từ state; hai người gán đồng thuận đủ cao.
- [ ] Tiêu chí phát hành đã viết ra và có ngày.
- [ ] Bốn tập chia theo nhóm; test đã khoá; không tập nào ngoài train bị augment.
- [ ] Có một tập đánh giá khác phân phối train.
- [ ] Đã chấm model gốc trên dữ liệu train; bộ đó còn chỗ để học.
- [ ] Lời hỏi mới đã chấm trên cả tập ngoài miền.
- [ ] Các biến thể của một câu (không dấu, teencode, bản dịch) chung `group`; script train chia theo `group`.
- [ ] Đã xem tỉ lệ đáp án, độ dài option, độ dài state, số option so với production.
- [ ] Có ca vắng đáp án, thiếu bằng chứng, minimal pair, kèm đối chứng.
- [ ] Đã đọc điều khoản của model dùng để sinh dữ liệu hoặc nhãn.

**Khi train**

- [ ] Model gốc chạy qua pipeline cho ra đúng số đã công bố.
- [ ] Chạy thử, học thuộc và positive control đều đạt.
- [ ] Đã đọc 20 ví dụ sau augment và sau tokenize.
- [ ] Số lần cập nhật weights hợp lý; option được shuffle.

**Trước khi phát hành**

- [ ] T fit trên dữ liệu giống production, không trùng train; `fit_temperature` tìm được T.
- [ ] Mốc so sánh cũng đã được calibrate trên cùng tập.
- [ ] Kết quả theo từng câu hỏi và từng nhóm, có khoảng tin cậy ghép cặp, 3 seed.
- [ ] Đã đo quên, đảo option, ngoài phạm vi và câu dài.
- [ ] Đã đếm câu sai có xác suất từ 0.9, trước và sau khi train, theo từng nhóm.
- [ ] Ngưỡng tính lại cho bản này.
- [ ] Temperature, tokenizer, prompt và ngưỡng nằm trong cùng bản phát hành.
- [ ] Chạy song song trên traffic thật; có lấy mẫu kiểm phần đã tự động.

---

## Nguồn tham khảo

Đối chiếu ngày 30/12/2026. Số liệu do tác giả từng nguồn tự báo cáo, trừ [24] là số tự đo. Các nguồn [17] đến [23] chỉ đọc phần abstract, và bài chỉ dùng những ý có trong abstract.

| # | Nguồn | Dùng cho |
|---|---|---|
| [1] | Geuter, Alvarez-Melis — *Releasing the Inner Jev*, arXiv 2610.17205v1. https://arxiv.org/abs/2610.17205 | So LoRA, head và loss; mức tăng theo cỡ model; validation; sắp option; T < 1. Recipe được chọn trên chính benchmark chính của bài, có kiểm thêm 7 tập ngoài |
| [2] | Li, Wagle — *LLM-as-Jev*, arXiv 2610.02076v2. https://arxiv.org/abs/2610.02076 | Hại của dữ liệu hẹp; KL anchor; LoRA so với train toàn bộ |
| [3] | Wilson Wu — *Train Your Own Jev*. https://wilsonwu.me/blog/2026/train-your-own-jev/ | Scoring rule, dựng prompt, bộ nhớ logits, chia rồi mới augment. Script của bài mới chạy thử trên CPU với bản 0.8B |
| [4] | Kev — `PLAN.md`, commit `d65de5c`. https://github.com/jaredpalmer/kev | Nhật ký thí nghiệm, gồm cả kết quả âm tính |
| [4a] | Kev issue #8. https://github.com/jaredpalmer/kev/issues/8 | Tính sẵn số ngày |
| [4b] | Kev — skill `kev-finetune` và model card, cùng commit. https://github.com/jaredpalmer/kev/tree/main/skills/kev-finetune | Cỡ dữ liệu, cấu hình, ca vắng đáp án, kiểm quên, chi phí |
| [4c] | Kev issue #48. https://github.com/jaredpalmer/kev/issues/48 | Accuracy theo độ dài tài liệu |
| [5] | Strands Decider — skill `customize-decider` và `research/`, commit `2f04c23`. https://github.com/strands-labs/strands-decider | Thứ tự việc nên thử, nhãn, cỡ test, minimal pair, dữ liệu tổng hợp, nhiễu giữa các lần train |
| [5a] | Strands Decider issue #150. https://github.com/strands-labs/strands-decider/issues/150 | Kiểm định độc lập về xác suất, gồm câu ngoài phạm vi |
| [5b] | Strands Decider issue #131. https://github.com/strands-labs/strands-decider/issues/131 | Weights không được nạp |
| [6] | Laya — `docs/finetune.md` và model card, commit `ea0e4d3`. https://github.com/NandhaKishorM/laya | Recipe, bảng temperature, số lần cập nhật |
| [7a] | Laya issue #887. https://github.com/NandhaKishorM/laya/issues/887 | So RLCD với cross-entropy mềm |
| [7b] | Laya issue #963. https://github.com/NandhaKishorM/laya/issues/963 | Sập về phân phối đều khi ít dữ liệu |
| [7c] | Laya issue #394. https://github.com/NandhaKishorM/laya/issues/394 | Ngưỡng không chuyển giữa các số option. Một phần do bảng T hỏng ở nhóm từ 11 option |
| [7d] | Laya issue #377. https://github.com/NandhaKishorM/laya/issues/377 | Bỏ qua phủ định |
| [7e] | Laya issue #156. https://github.com/NandhaKishorM/laya/issues/156 | Trả lời theo chữ của nhãn |
| [7f] | Laya issue #131. https://github.com/NandhaKishorM/laya/issues/131 | Không chọn mức đầu |
| [7g] | Laya issue #1811. https://github.com/NandhaKishorM/laya/issues/1811 | Logits lệch thứ tự nhãn |
| [7h] | Laya issue #1535. https://github.com/NandhaKishorM/laya/issues/1535 | Gradient sai trên MPS |
| [7i] | Laya issue #538. https://github.com/NandhaKishorM/laya/issues/538 | Option trùng nhau sau khi cắt |
| [8] | H2O.ai — model card H2O-Lightning-4B. https://huggingface.co/h2oai/h2o-lightning-4b | T theo nhóm, ECE gộp và theo task, tokenizer, FP8, mất khả năng sinh văn bản. Card tự ghi số calibration là in-sample, và tỉ lệ nhãn train của vài họ câu được đặt theo bộ test |
| [9] | Bespoke Labs — Nimble, commit `d53e576`. https://github.com/bespokelabsai/nimble | Cặp tương phản, T nằm ngoài LoRA, kết quả train |
| [10] | Together AI — *How to train your own Jev for $17* và repo Tev1. https://www.together.ai/blog/how-to-train-your-own-jev | SFT chữ cái |
| [11] | GLiNER2 — `tutorial/8-train_data.md`, `tutorial/9-training.md`, commit `f3e0958`. https://github.com/fastino-ai/GLiNER2 | Tham số khi bật LoRA |
| [11a] | GLiNER2 issue #183. https://github.com/fastino-ai/GLiNER2/issues/183 | Nhãn đúng bị train như nhãn sai |
| [12] | Cloudflare — *Introducing Clef*. https://blog.cloudflare.com/clef-decision-models/ | Recipe và cảnh báo về khả năng tổng quát |
| [13] | Anthus — *Fine-Tuning Jev: You Can't. Here's What Gets You the Same Effect*, 21/09/2026. https://anth.us/articles/a56c6426/fine-tuning-jev/ | So hiệu chỉnh, thêm câu hỏi và train. Dữ liệu dựng sẵn, người gán là script, tác giả bán dịch vụ liên quan |
| [14] | Anthus — *Distilling an Aligned Jev System into a Classifier You Own*, 21/09/2026. https://anth.us/articles/7babb6b7/distilling-jev-into-a-classifier/ | Distill. Cùng bộ dữ liệu và lưu ý như [13] |
| [15] | Terranet — *Fine-tuning a decision model: what you can change in Laya, Jev, Gemini Decision 1 and OpenAI's Decisions API*, cập nhật 18/11/2026. https://terranettechnologies.com/blog/fine-tuning-decision-models-jev-laya | API nào chưa cho fine-tune; lỗi fit T trên dữ liệu train. Nguồn thứ cấp |
| [16] | *Can JEV Be Used as a Confident Classifier?*, alphaXiv, 09/2026. https://www.alphaxiv.org/abs/2609.can-jev-be-used-as-a-confident-classifier-a-calibration-study-on-conflict-type-classification-in-rag | Mô tả option chi tiết. 453 câu, một lần chạy |
| [17] | Guo và cộng sự — *On Calibration of Modern Neural Networks*. https://arxiv.org/abs/1706.04599 | Temperature scaling |
| [18] | Ovadia và cộng sự — *Can You Trust Your Model's Uncertainty?* https://arxiv.org/abs/1906.02530 | Calibration khi phân phối lệch |
| [19] | Zheng và cộng sự — *Large Language Models Are Not Robust Multiple Choice Selectors*. https://arxiv.org/abs/2309.03882 | Thiên vị theo vị trí và ký tự nhãn |
| [20] | Northcutt và cộng sự — *Pervasive Label Errors in Test Sets*. https://arxiv.org/abs/2103.14749 | Nhãn sai trong tập test |
| [21] | Gardner và cộng sự — *Evaluating Models' Local Decision Boundaries via Contrast Sets*. https://arxiv.org/abs/2004.02709 | Minimal pair |
| [22] | Kumar và cộng sự — *Fine-Tuning can Distort Pretrained Features*. https://arxiv.org/abs/2202.10054 | Train toàn bộ weights và dữ liệu ngoài phân phối (ảnh) |
| [23] | Kumar và cộng sự — *Verified Uncertainty Calibration*. https://arxiv.org/abs/1909.10155 | ECE đánh giá thấp lỗi calibration |
| [24] | Số tự đo ngày 29/12/2026, `d3-mini` revision `df99bf4`, vLLM 0.35.0, một RTX 3090 24 GB | Mọi số ở [§2.11](#211-một-lần-làm-thật-guardrail-cho-bot-bán-hàng-tiếng-việt) và các chỗ ghi [24]. Câu trong miền do AI viết, không có hội thoại khách thật; bộ câu chưa công bố nên người đọc chưa chạy lại được. Calibration và bootstrap tính bằng [`scripts/calibration.py`](scripts/calibration.py) |
| [25] | `d3-mini` — model card. https://huggingface.co/vllm-sr/d3-mini | Kích thước, base, giấy phép |
| [26] | *vi-injection-bench*, revision `649cc9f`. https://huggingface.co/datasets/Tiendat88/vi-injection-bench | Tập gold và bình luận mạng thật dùng làm bộ ngoài miền. Train 2 có dùng phần câu viết riêng của cùng tác giả, nên điểm trên gold có thể cao hơn thực tế |
| [27] | vLLM Semantic Router — `ft_trainer.py`. https://github.com/vllm-project/semantic-router/blob/main/tools/recipe-lab/recipe_lab/rsi/d3/ft_trainer.py | Script train LoRA cho họ `d3`, cách chia validation |
