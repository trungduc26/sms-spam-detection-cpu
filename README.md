# Phát hiện tin nhắn rác (SMS Spam Detection) trên CPU

## 1. Giới thiệu

Dự án so sánh 4 mô hình phân loại tin nhắn spam/ham trên bộ dữ liệu **UCI SMS Spam Collection**,
tập trung vào **Precision / Recall / F1 của lớp spam** và chi phí tính toán trên **CPU**
(thời gian huấn luyện, thời gian suy luận).

| Mô hình | Đặc trưng | Thư viện |
|---|---|---|
| Naive Bayes (`MultinomialNB`) | TF-IDF (1–2 gram) | scikit-learn |
| SVM (`LinearSVC`, hiệu chỉnh xác suất) | TF-IDF (1–2 gram) | scikit-learn |
| BiLSTM | Embedding học từ đầu | PyTorch |
| Transformer (`prajjwal1/bert-tiny`) | WordPiece | Hugging Face |

Cấu trúc thư mục:

```
data/SMSSpamCollection     # dữ liệu gốc (tự tải, xem mục 2)
src/preprocess.py          # làm sạch, loại trùng, chia train/val/test
src/common.py              # seed, chọn ngưỡng, ghi metric dùng chung
src/train_ml.py            # Naive Bayes + SVM
src/train_lstm.py          # BiLSTM
src/train_transformer.py   # bert-tiny fine-tune
src/evaluate_all.py        # bảng tổng hợp + biểu đồ
src/error_analysis.py      # ví dụ false positive / false negative
src/run_all.py             # chạy toàn bộ pipeline
results/                   # kết quả sinh ra sau khi chạy
```

## 2. Cài đặt và chạy

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

Tải dữ liệu **SMS Spam Collection** tại
https://archive.ics.uci.edu/dataset/228/sms+spam+collection , giải nén và đặt file
`SMSSpamCollection` vào thư mục `data/`.

Chạy toàn bộ pipeline:

```bash
python src/run_all.py
```

Hoặc chạy từng bước theo thứ tự: `preprocess.py` → `train_ml.py` → `train_lstm.py` →
`train_transformer.py` → `evaluate_all.py` → `error_analysis.py`.
Lần đầu chạy Transformer cần Internet để tải mô hình từ Hugging Face.

Đầu ra nằm trong `results/`: `summary.csv`, `summary.md`, `spam_metrics.png`,
`confusion_matrices.png`, `error_analysis.txt`.

## 3. Phương pháp

### 3.1 Làm sạch văn bản
- Chuyển chữ thường.
- Thay URL, email và số dài (từ 5 chữ số) bằng `<url>`, `<email>`, `<num>` thay vì xóa,
  vì đây là tín hiệu mạnh của tin spam.
- Giữ các ký hiệu `£ $ € ! ?`.
- Hai phiên bản văn bản: `text_ml` (làm sạch kỹ hơn, dùng cho TF-IDF) và `text_nn`
  (giữ gần nguyên bản, dùng cho LSTM và Transformer).

### 3.2 Chia dữ liệu
- Loại tin trùng lặp (và tin trùng nội dung nhưng khác nhãn) **trước khi chia**, để không rò rỉ
  dữ liệu giữa các tập.
- Chia 70% train / 15% val / 15% test, có `stratify` theo nhãn, `random_state=42`.
- TF-IDF và từ điển của LSTM chỉ được xây từ tập train.

### 3.3 Chọn ngưỡng và siêu tham số
- Cả 4 mô hình xuất ra xác suất lớp spam cho val và test.
- Ngưỡng quyết định là ngưỡng cho **F1 lớp spam cao nhất trên tập val**, sau đó áp dụng cho test.
- Siêu tham số (alpha của Naive Bayes, C của SVM) và epoch tốt nhất (LSTM, Transformer) cũng chọn trên val.
- Tập test chỉ dùng để báo cáo kết quả cuối, không dùng để chọn gì.
- Mất cân bằng lớp được xử lý bằng cùng một trọng số lớp spam (tỉ lệ ham/spam, tối đa 3)
  cho SVM, BiLSTM và Transformer. Naive Bayes không có trọng số lớp.
- Ngoài Precision/Recall/F1 tại ngưỡng đã chọn, báo cáo thêm PR-AUC (không phụ thuộc ngưỡng).

### 3.4 Đo chi phí CPU
- `train_time_sec`: tổng thời gian huấn luyện, gồm cả chọn siêu tham số.
- `infer_ms_per_msg`: thời gian suy luận trung bình mỗi tin nhắn trên tập test
  (với mô hình TF-IDF có tính cả bước vector hóa).

## 4. Kết quả

| model | spam_precision | spam_recall | spam_f1 | spam_pr_auc | threshold | train_time_sec | infer_ms_per_msg |
|---|---|---|---|---|---|---|---|
| NaiveBayes_TFIDF | 0.9785 | 0.9286 | 0.9529 | 0.9745 | 0.37 | 0.0961 | 0.0139 |
| SVM_TFIDF | 0.93 | 0.949 | 0.9394 | 0.9777 | 0.23 | 0.2917 | 0.0167 |
| BiLSTM_PyTorch | 0.9293 | 0.9388 | 0.934 | 0.9722 | 0.38 | 58.4133 | 0.2829 |


Biểu đồ so sánh và ma trận nhầm lẫn:

![So sánh Precision/Recall/F1](results/spam_metrics.png)
![Confusion matrix](results/confusion_matrices.png)

Cấu hình máy chạy: CPU `<tên CPU>`, RAM `<…>` GB, Python `<…>`, PyTorch `<…>`.

## 5. Nhận xét

> *Điền dựa trên bảng kết quả và `results/error_analysis.txt`. Xóa phần gợi ý sau khi viết xong.*

- **Mô hình tốt nhất về F1 lớp spam:** … (F1 = …, P = …, R = …).
- **So sánh mô hình cổ điển và mô hình sâu:** Naive Bayes/SVM đạt F1 … trong … giây huấn luyện,
  trong khi BiLSTM/Transformer đạt … trong … giây. Mô hình sâu có đáng đánh đổi chi phí CPU không? …
- **Precision và Recall:** mô hình nào thiên về bỏ sót spam (Recall thấp), mô hình nào thiên về
  báo nhầm tin thường (Precision thấp)? …
- **Phân tích lỗi:** các tin spam bị bỏ sót thường thuộc dạng … (ví dụ quảng cáo ringtone, quiz,
  không có từ khóa rõ). Các tin thường bị báo nhầm thường chứa … (ví dụ "password", "free").
- **Khuyến nghị:** nếu triển khai trên CPU, nên chọn … vì …

## 6. Hạn chế

- Tập test nhỏ (khoảng `<số>` tin spam), nên chênh lệch vài phần trăm giữa các mô hình chỉ tương
  ứng với một vài tin nhắn. Kết quả chỉ chạy một seed (42), chưa có khoảng tin cậy.
- Dữ liệu chỉ có tiếng Anh và đã cũ (thu thập khoảng 2011), chưa phản ánh spam hiện nay
  (phishing, link rút gọn…).
- Transformer chỉ dùng `bert-tiny` để vừa với CPU; mô hình lớn hơn như DistilBERT có thể cho
  kết quả tốt hơn nhưng chậm hơn nhiều.
- Siêu tham số chỉ tìm trên lưới nhỏ; BiLSTM chưa dùng embedding huấn luyện sẵn.
- Thời gian đo trên một máy cụ thể, có thể khác trên máy khác.

## 7. Tài liệu tham khảo

- Almeida, T. A., Gómez Hidalgo, J. M., Yamakami, A. (2011). *Contributions to the study of SMS
  spam filtering: new collection and results.* ACM DocEng. Dữ liệu: UCI SMS Spam Collection.
- PyTorch NLP Tutorials: https://pytorch.org/tutorials/ (tham khảo cho BiLSTM).
- Hugging Face, Text classification: https://huggingface.co/docs/transformers/tasks/sequence_classification
- Turc, I. et al. (2019). *Well-Read Students Learn Better: On the Importance of Pre-training
  Compact Models.* Mô hình `prajjwal1/bert-tiny`.