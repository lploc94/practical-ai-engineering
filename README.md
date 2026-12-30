# Practical AI Engineering

Tài liệu tiếng Việt cho kỹ sư đang đưa LLM và các hệ thống AI vào sản phẩm thật.

Mở API ra gọi thử một model thì không khó. Phần khó đến sau: chọn embedding model nào cho search, vì sao hoá đơn API tăng theo số lượt hội thoại, làm sao để model trả về JSON mà code không phải đoán, và phải làm gì khi hệ thống bị tấn công lúc nửa đêm. Repo này gom những câu hỏi đó thành các tài liệu chuyên sâu, mỗi tài liệu đi từ cơ chế đến quyết định thiết kế và vận hành.

## Có gì trong repo

| Chủ đề | Bạn sẽ nắm được | Cập nhật |
|---|---|---|
| [**Embeddings**](./docs/embeddings/) | Embedding hoạt động thế nào, chọn model và similarity metric, semantic search, RAG, recommendation, chọn vector database, chunking, hybrid search, evaluation và observability | 11/2026 |
| [**Multi-turn Conversation & Prompt Caching**](./docs/multi-turn-conversation/) | Lịch sử hội thoại được gửi lên model ra sao, vì sao cache khớp theo prefix, cấu hình cache và giá theo từng provider, rút gọn context, tìm nguyên nhân cache miss | 11/2026 |
| [**Structured Output**](./docs/structured-output/) | Các mức đảm bảo từ prompt đến constrained decoding, JSON Schema trên OpenAI, Claude, Gemini, Grok và engine self-hosted, validate, retry, streaming, eval | 11/2026 |
| [**Tool Use**](./docs/tool-use/) | Vòng lặp tool call trên API stateless, tool definition trong prompt và cache, `tool_choice`, gọi song song, trạng thái reasoning phải gửi lại, khác biệt giữa provider và engine self-hosted, thiết kế tool và tool result, xử lý lỗi, giới hạn vòng lặp, xác nhận và idempotency, prompt injection, eval bằng pass^k | 11/2026 |
| [**Decision Models**](./docs/decision-models/) | Model trả về lựa chọn kèm xác suất thay vì sinh văn bản: bốn loại câu hỏi, calibration và confidence, TypeSafe Jev, Cloudflare Clef, OpenAI Decisions API, Microsoft, Liquid và model open-weight chạy local, 16 bài toán ứng dụng có hướng dẫn (triage, guardrail, lọc RAG, rerank, cascade trích xuất, chọn tool, taxonomy, ghép thực thể), đặt ngưỡng, eval | 11/2026 |
| [**Prompt Engineering**](./docs/prompt-engineering/) | Vì sao prompt nhạy cảm và gắn với model, phân quyền giữa các message, few-shot dạy model điều gì, tài liệu dài, thay thế prefill và temperature, lưu và version prompt, regression test, chuyển model, prompt tiếng Việt | 11/2026 |
| [**Under Attack**](./docs/under-attack/) | Runbook xử lý DDoS cho server vật lý đặt sau Cloudflare, xếp theo thời gian từ lúc phát hiện: Under Attack Mode, security rules, rate limiting, xử lý khi lộ IP origin | 11/2026 |
| [**Streaming**](./docs/streaming/) | SSE hoạt động thế nào, event model của OpenAI, Claude, Gemini và engine tự host, stream qua proxy và CDN, stream kèm tool call, JSON và reasoning, đứt kết nối, retry, resume và huỷ | 11/2026 |
| [**Reasoning Models**](./docs/reasoning-models/) | Thinking token, effort và budget trên OpenAI, Claude, Gemini, Grok và model open-weight, tác vụ nào đáng bật reasoning, reasoning trong hội thoại nhiều lượt, kết hợp tool use và structured output, chi phí và eval | 11/2026 |
| [**Multimodal**](./docs/multimodal/) | Model đọc ảnh, PDF và âm thanh thế nào, chi phí token của ảnh theo provider, tiền xử lý ảnh, pipeline xử lý tài liệu, OCR chuyên dụng, trích xuất có cấu trúc, eval cho tác vụ vision | 11/2026 |
| [**Evaluation**](./docs/evaluation/) | Golden dataset, grader bằng code và LLM-as-judge, phương sai và cỡ mẫu, regression test khi đổi prompt hoặc model, eval trong CI, eval online | 11/2026 |
| [**LLM Observability**](./docs/llm-observability/) | Trace và span cho lượt gọi model, metric riêng của LLM, OpenTelemetry GenAI, theo dõi chi phí, feedback người dùng, phát hiện drift, alert | 11/2026 |
| [**Agents**](./docs/agents/) | Workflow hay agent, các pattern workflow, quản lý context và memory, orchestrator–worker, sandbox và computer use, framework, điều kiện dừng và ngân sách, human-in-the-loop, eval và vận hành agent | 11/2026 |
| [**RAG nâng cao**](./docs/advanced-rag/) | Query rewriting, reranking, contextual retrieval, GraphRAG, metadata filtering, RAG đa phương thức, trích dẫn nguồn, cập nhật index, phân quyền tài liệu | 11/2026 |
| [**MCP**](./docs/mcp/) | Host, client, server, tools và resources, vòng đời request, transport stdio và Streamable HTTP, authorization OAuth, SDK, MCP connector của provider, thiết kế, deploy và bảo mật MCP server | 11/2026 |
| [**Model Routing**](./docs/model-routing/) | Rate limit, retry và backoff, routing theo độ khó và chi phí, LLM gateway, chuỗi fallback giữa các model và provider | 11/2026 |
| [**Cost Optimization**](./docs/cost-optimization/) | Chi phí đến từ đâu, đo chi phí theo request và feature, prompt caching, Batch API, chọn model, rút gọn context, semantic cache, hạn mức theo tenant | 11/2026 |
| [**Latency**](./docs/latency/) | TTFT, prefill và decode, streaming, chế độ nhanh của provider, chạy song song, speculative decoding, timeout và hedging, giảm số lượt gọi nối tiếp | 11/2026 |
| [**Bảo mật LLM**](./docs/llm-security/) | Prompt injection trực tiếp và gián tiếp, rò rỉ dữ liệu, phân quyền cho tool và agent, tách nguồn tin cậy, kiểm soát output, threat modeling, red teaming | 11/2026 |
| [**Guardrails**](./docs/guardrails/) | Moderation input và output, classifier open-weight, phát hiện PII cho tiếng Việt, guardrail khi stream, xử lý refusal, chọn ngưỡng | 11/2026 |
| [**Fine-tuning**](./docs/fine-tuning/) | Khi nào nên fine-tune, SFT, DPO, LoRA và QLoRA, distillation, fine-tune qua API và open-weight, chuẩn bị dữ liệu, eval trước và sau, serving LoRA adapter | 11/2026 |
| [**Fine-tune Decision Model**](./docs/fine-tuning-decision-models/) | Khi nào nên train thay vì sửa câu hỏi hay calibrate lại, head, LoRA và loss, nhãn, ca khó và dữ liệu tổng hợp, chia tập, thứ tự option, temperature sau khi train, đánh giá ghép cặp, các lỗi hỏng ngầm, một lần làm thật với tiếng Việt | 12/2026 |
| [**Self-hosting LLM**](./docs/self-hosting-llm/) | VRAM cho weights và KV cache, quantization, vLLM, SGLang, llama.cpp, chọn GPU, benchmark trên tải thật, so chi phí với API | 11/2026 |
| [**Deploying AI Systems**](./docs/deploying-ai-systems/) | Các tầng của hệ thống AI, đo công suất bằng tải open-loop, capacity planning, GPU trên Kubernetes, graceful shutdown, autoscaling, routing cho LLM, vector database production, alert theo SLO, xử lý sự cố | 11/2026 |

## Cách đọc

Mỗi tài liệu viết để đọc độc lập, không cần đọc theo thứ tự giữa các chủ đề. Bên trong, nội dung chia ba phần:

1. **Nền tảng**: cơ chế và lý do đằng sau, đủ để bạn tự suy luận khi gặp trường hợp tài liệu không nhắc tới.
2. **Theo provider và công cụ**: tham số, giới hạn và khác biệt giữa các provider, engine hoặc công cụ. Tên phần đổi theo chủ đề, ví dụ "Streaming theo provider" hay "Inference engine và phần cứng".
3. **Thiết kế và vận hành**: đánh đổi khi đưa vào production, failure mode thường gặp, checklist.

Nếu đang cần giải quyết một vấn đề cụ thể, bắt đầu từ bảng **Tra cứu nhanh** ngay sau mục lục, hoặc mục **Failure modes thường gặp** gần cuối phần thiết kế và vận hành.

Ba tài liệu có cấu trúc khác:

- **Decision Models** có thêm một phần hướng dẫn theo bài toán ứng dụng, nên thiết kế và vận hành là Phần 4.
- **Embeddings** chia thành Nền tảng, Hệ thống và ứng dụng, Vận hành và tối ưu. Bảng tra cứu ở đầu tài liệu có tên *TL;DR — Cheat Sheet*.
- **Under Attack** là runbook, xếp theo thời gian từ lúc phát hiện tấn công. Lỗi hay gặp nằm ở Phụ lục 3.

Đầu mỗi tài liệu ghi tháng của bản hiện tại. Giá, giới hạn và tham số API thay đổi nhanh, nên với số liệu quan trọng hãy đối chiếu lại với nguồn ở mục **Nguồn tham khảo** cuối bài. Thuật ngữ kỹ thuật và tên field giữ nguyên tiếng Anh để bạn dễ đối chiếu với docs và code. Code ví dụ chạy được nằm trong thư mục `scripts/` của từng chủ đề.

## Bản quyền

© 2026 Thorn Lee. Bảo lưu mọi quyền.

Mọi người được đọc tài liệu thoải mái. Nếu chưa có văn bản cho phép của tác giả, bạn không được sao chép, đăng lại, chỉnh sửa hay đứng tên nội dung này, dù toàn bộ hay một phần. Xem chi tiết ở [LICENSE](./LICENSE).
