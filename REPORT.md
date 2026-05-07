# Lab 21 — Evaluation Report

**Học viên**: Nguyễn Xuân Mong — 2A202600246
**Ngày nộp**: 2026-05-07
**Submission option**: A (lightweight)

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `alpaca_gpt4_data_vi.json` (khoảng ~52,000 samples)
- **max_seq_length**: Tự động tính toán theo p95 token length
- **GPU**: Tesla T4, 15.6 GB VRAM (Google Colab / Kaggle)
- **Training cost**: ~$0.07 (~11.3 phút @ $0.35/hr)

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|------------------|------------|-----------|-----------|------------|
| 8    | 1,843,200        | ~3.79 min  | 9.08 GB   | 1.5574    | 4.75       |
| 16   | 3,686,400        | ~3.92 min  | 8.49 GB   | 1.5161    | 4.55       |
| 64   | 14,745,600       | ~3.61 min  | 9.87 GB   | 1.4766    | 4.38       |
| Base | -                | -          | -         | N/A       | N/A        |

## 3. Loss Curve Analysis
*(Hình ảnh đính kèm: `loss_curve.png`)*
- **Quan sát**: Quá trình training diễn ra khá ổn định. Train loss giảm đều từ mức ~1.61 xuống mức ~1.34 - 1.47 tuỳ theo rank. Vì sử dụng chế độ T4 mode (tắt eval trong quá trình training để tiết kiệm VRAM), nên biểu đồ chỉ hiển thị training loss. Hiện tại không thấy dấu hiệu của overfitting ở training loss, đồ thị giảm dần và bắt đầu tiệm cận mức hội tụ ở các step cuối.

## 4. Qualitative Comparison (5 examples)

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu và từ đó có thể dự đoán hoặc phân loại mới. Tính toán này không dựa tr...
**Fine-tuned (r=16)**: Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI (trí tuệ nhân ...
**Nhận xét**: **Improved** - Bản fine-tuned diễn đạt tự nhiên hơn, trôi chảy hơn thay vì văn phong hơi máy móc (dịch word-by-word) của bản gốc.

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Để tính số Fibonacci thứ n, bạn có thể sử dụng hàm đệ quy hoặc vòng lặp. Đây là một đoạn mã Python cho phép bạn tính số Fibonacci thứ n: \n```python\ndef fibonacci(n):\n    if n <= 0:\n        return "N p...
**Fine-tuned (r=16)**: Để tính số Fibonacci thứ n, bạn có thể viết một đoạn code Python như sau: \n```python\ndef fibonacci(n):\n    if n < 0:\n        raise ValueError("Input phải là một số nguyên dương.")\n    elif n == 0:...
**Nhận xét**: **Improved** - Bản fine-tuned đi thẳng vào việc tạo code, bắt lỗi edge case (`raise ValueError`) có vẻ chặt chẽ và chuyên nghiệp hơn so với việc trả về string báo lỗi ở Base model.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: 1. Thân thiện với người dùng: Mục đích của thiết kế UI/UX là cung cấp trải nghiệm người dùng thân thiện, dễ sử dụng và thân thiện. Điều này có thể được thể hiện thông qua việc sắp xếp bố cục, màu sắc,...
**Fine-tuned (r=16)**: 1. Chuyển đổi: UI/UX thiết kế phải hướng tới việc giúp người dùng thực hiện hành động. 2. Thích ứng: UI/UX thiết kế phải thích ứng với nhiều loại thiết bị và kích thước màn hình. 3. Đơn giản: UI/UX th...
**Nhận xét**: **Same/Slightly Improved** - Base đi sâu vào phân tích 1 điểm trước, trong khi bản Fine-tuned bám sát định dạng "liệt kê" nhanh chóng đi thẳng vào các điểm gạch đầu dòng rõ ràng hơn.

### Example 4
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai phương pháp cải thiện hiệu năng của mô hình NLU (NLP) bằng cách sử dụng các phép biến đổi thấp độ phức tạp. LoRA là phương pháp cải thiện hi...
**Fine-tuned (r=16)**: LoRA (Layer-wise Adaptive Regularization Optimization) và QLoRA (Quantized LoRA) là hai phương pháp regularization được phát triển để cải thiện hiệu quả và độ ổn định của các mạng neural network trong...
**Nhận xét**: **Degraded** - Bản Fine-tuned lại bị ảo giác (hallucination) nghiêm trọng khi viết sai định nghĩa viết tắt của LoRA thành "Layer-wise Adaptive Regularization Optimization", trong khi bản Base viết đúng là "Low-Rank Adaptation".

### Example 5
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
**Base**: Prompt engineering, RAG (retrieval augmented generation), và fine-tuning là ba cách khác nhau để cải thiện hiệu suất của mô hình máy học. Prompt engineering là một kỹ thuật để cải thiện hiệu suất của ...
**Fine-tuned (r=16)**: Prompt engineering, RAG và fine-tuning là ba kỹ thuật khác nhau được sử dụng trong lĩnh vực AI và tự động hóa. Prompt engineering là một kỹ thuật tập trung vào việc xây dựng câu lệnh (prompt) để giúp ...
**Nhận xét**: **Same** - Cả hai model đều bắt đầu với một câu dẫn nhập tương tự nhau và giải nghĩa prompt engineering khá mạch lạc.

## 5. Conclusion về Rank Trade-off

- **Rank nào cho ROI tốt nhất trên dataset này? Tại sao?**
  Rank 16 (r=16) cho ROI (Return on Investment) tốt nhất. So với r=8, r=16 cải thiện Perplexity đáng kể (giảm từ 4.75 xuống 4.55) mà VRAM và thời gian training gần như không đổi. 
- **Khi nào tăng rank không còn cải thiện perplexity (diminishing returns)?**
  Khi tăng rank từ 16 lên 64, số lượng tham số cần train tăng gấp 4 lần (từ 3.6 triệu lên 14.7 triệu) nhưng độ cải thiện perplexity lại bắt đầu có xu hướng giảm nhẹ dần về biên độ (từ 4.55 xuống 4.38 - mức cải thiện 0.17 so với 0.2 khi từ 8 lên 16). Việc tăng thêm rank nữa (ví dụ r=128) có lẽ sẽ đem lại sự đánh đổi không đáng kể và tốn kém VRAM.
- **Recommendation: Nếu deploy production, bạn chọn rank nào? Tại sao?**
  Nếu triển khai production, tôi sẽ chọn **Rank 16**. Với mức hiệu năng cải thiện tốt cùng size adapter rất nhỏ, r=16 cân bằng tối ưu giữa việc tiết kiệm tài nguyên hệ thống (inference/VRAM) và đảm bảo được độ chất lượng ngôn ngữ (perplexity 4.55). Tuy nhiên, nếu server production có phần cứng đủ mạnh (A100/L4) và cần khai thác tối đa độ chính xác (ví dụ cho domain knowledge đặc thù), thì có thể dùng r=64 do adapter vẫn load đủ nhanh.

## 6. What I Learned
- **Về cấu hình VRAM**: Gradient checkpointing và Quantization 4-bit (NF4) đóng vai trò sống còn để chạy được model 3B parameters trên card T4 16GB mà không bị OOM.
- **Về đánh giá model (Hallucination)**: Thậm chí khi model đã được fine-tune để có văn phong mượt mà hơn, nó vẫn có rủi ro bị ảo giác (như việc giải thích sai từ viết tắt LoRA ở ví dụ 4). Do đó phải đánh giá kỹ lưỡng bằng qualitative comparison thay vì chỉ tin vào con số perplexity.
- **Về ROI của Rank (LoRA)**: Tham số rank lớn hơn không phải lúc nào cũng tối ưu tuyến tính, đôi khi chỉ cần lượng tham số rất nhỏ (1-2% base model) là đã học được cấu trúc của task mới.

- **Checkpoint: Link Upload len Hugging Face** https://huggingface.co/mong1236/qwen2.5-3B/tree/main