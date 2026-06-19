# Nội dung slide: Phân tích kiến trúc mô hình MDD

Tài liệu tập trung vào kiến trúc mô hình được triển khai trong
`mdd_kaggle_train.ipynb`. Thời lượng trình bày đề xuất: 7--10 phút.

---

## Slide 1 — Bài toán và đầu vào mô hình

Mục tiêu của mô hình là dự đoán chuỗi âm vị người học thực tế đã phát ra.

Mô hình nhận đồng thời:

```text
Audio waveform
Canonical phoneme sequence
```

Đầu ra:

```text
Predicted phoneme sequence
```

Ý tưởng chính:

- Audio cung cấp bằng chứng âm học.
- Canonical cung cấp nội dung phát âm chuẩn.
- Cross-attention giúp mô hình đối chiếu hai nguồn biểu diễn.
- CTC sinh chuỗi âm vị mà không cần alignment ở cấp frame.

---

## Slide 2 — Data Preparation

Mỗi mẫu dữ liệu gồm:

| Thành phần | Ý nghĩa |
|---|---|
| `path` | Đường dẫn audio |
| `canonical` | Chuỗi âm vị chuẩn |
| `transcript` | Chuỗi âm vị thực tế, dùng làm nhãn |

Tiền xử lý:

```text
Audio
→ đọc bằng Librosa
→ resample 16 kHz
→ feature extractor
→ padding + attention mask

Canonical / Transcript
→ tách token
→ ánh xạ token ID
→ padding
```

Thông số chính:

- 3.180 mẫu có nhãn.
- 2.862 mẫu train và 318 mẫu dev.
- Vocabulary gồm 122 token, bao gồm CTC blank tại ID 0.

---

## Slide 3 — Sơ đồ kiến trúc tổng thể

```text
                         PHONETIC BRANCH

Audio waveform
      │
      ▼
Pretrained Wav2Vec2
      │
      │  H_w2v ∈ R^(B×T×H)
      ▼
2-layer Conv1D Stack
      │
      ▼
BiLSTM Phonetic Encoder
      │
      │  H_audio ∈ R^(B×T×H)
      ├──────────────────────────────────────────┐
      │                                          │
      │ Query                                    │
      ▼                                          │
Multi-Head Cross-Attention                       │
      ▲                                          │
      │ Key, Value                               │
      │                                          │
Canonical IDs                                    │
      │                                          │
      ▼                                          │
Embedding → BiLSTM → LayerNorm                   │
      │                                          │
      │  H_can ∈ R^(B×N×H)                       │
      └──────────────────────────────────────────┘

Attention Output ∈ R^(B×T×H)
      │
      ▼
Concat(H_audio, Attention Output)
      │
      │  R^(B×T×2H)
      ▼
Fusion Layer
      │
      │  R^(B×T×H)
      ▼
Linear Classifier
      │
      │  R^(B×T×V)
      ▼
CTC Decoding
      │
      ▼
Predicted phoneme sequence
```

Ký hiệu:

- \(B\): batch size.
- \(T\): số bước thời gian của đặc trưng audio.
- \(N\): số token canonical.
- \(H\): hidden dimension của backbone.
- \(V\): kích thước vocabulary.

---

## Slide 4 — Wav2Vec2 Backbone

Backbone:

```text
nguyenvulebinh/wav2vec2-base-vietnamese-250h
```

Đầu vào:

```text
X ∈ R^(B×L)
```

Trong đó \(L\) là số mẫu waveform sau padding.

Đầu ra:

```text
H_w2v ∈ R^(B×T×H)
```

Vai trò:

- Chuyển waveform thô thành biểu diễn tiếng nói theo thời gian.
- Downsample tín hiệu qua convolutional feature extractor.
- Mã hóa ngữ cảnh bằng Transformer encoder.
- Tận dụng tri thức từ quá trình tiền huấn luyện.

Thiết lập fine-tuning:

- Convolutional feature extractor được đóng băng.
- Transformer encoder và các tầng phía sau vẫn được tối ưu.

Với backbone được sử dụng, hidden dimension \(H\) là 768.

---

## Slide 5 — CNN Phonetic Encoder

Đầu vào:

```text
H_w2v ∈ R^(B×T×H)
```

Để dùng Conv1D, tensor được chuyển thành:

```text
R^(B×H×T)
```

Kiến trúc:

```text
Conv1D(H → H, kernel=3, padding=1)
→ BatchNorm1D
→ GELU
→ Dropout
→ Conv1D(H → H, kernel=3, padding=1)
→ BatchNorm1D
→ GELU
→ Dropout
```

Sau đó:

```text
H_cnn = Input + CNN(Input)
```

Đặc điểm:

- Kernel size 3 khai thác lân cận thời gian ngắn.
- Padding 1 giữ nguyên độ dài \(T\).
- Số kênh luôn bằng hidden dimension \(H\).
- Residual connection bảo toàn biểu diễn từ Wav2Vec2.

---

## Slide 6 — BiLSTM Phonetic Encoder

Đầu vào:

```text
H_cnn ∈ R^(B×T×H)
```

BiLSTM:

```text
input_size  = H
hidden_size = H / 2 cho mỗi hướng
```

Hai hướng được nối lại:

```text
H_bilstm ∈ R^(B×T×H)
```

Đầu ra cuối:

```text
H_audio = Dropout(
    LayerNorm(H_bilstm + H_cnn)
)
```

Vai trò:

- CNN học các mẫu âm học cục bộ.
- BiLSTM bổ sung ngữ cảnh trước và sau.
- Residual connection giúp giữ lại đặc trưng đầu vào.
- LayerNorm ổn định phân bố đặc trưng theo hidden dimension.

---

## Slide 7 — Linguistic Encoder

Đầu vào là canonical token IDs:

```text
C ∈ N^(B×N)
```

### Bước 1: Embedding

```text
Embedding(V → 128)
```

Đầu ra:

```text
E_can ∈ R^(B×N×128)
```

### Bước 2: BiLSTM

```text
input_size  = 128
hidden_size = H / 2 cho mỗi hướng
```

Đầu ra:

```text
H_can ∈ R^(B×N×H)
```

### Bước 3: Chuẩn hóa

```text
H_can = Dropout(LayerNorm(H_can))
```

Nhờ có cùng hidden dimension \(H\), biểu diễn canonical có thể được đưa trực tiếp
vào cross-attention cùng đặc trưng âm học.

---

## Slide 8 — Canonical Padding Mask

Các chuỗi canonical trong một batch có độ dài khác nhau nên cần padding:

```text
Canonical 1: [p1, p2, p3, PAD, PAD]
Canonical 2: [p1, p2, p3, p4,  p5]
```

Mask được xây dựng:

```python
key_padding_mask = linguistic.eq(PAD_TOKEN_ID)
```

Ví dụ:

```text
[False, False, False, True, True]
```

Mask được truyền vào cross-attention để:

- bỏ qua các token padding;
- ngăn attention phân bổ trọng số vào vị trí không có âm vị;
- hỗ trợ batch chứa canonical có độ dài khác nhau.

Nếu một chuỗi chỉ chứa padding, code mở vị trí đầu tiên để tránh toàn bộ key bị
mask và làm attention sinh giá trị không hợp lệ.

---

## Slide 9 — Multi-Head Cross-Attention

Đầu vào:

```text
Query: H_audio ∈ R^(B×T×H)
Key:   H_can   ∈ R^(B×N×H)
Value: H_can   ∈ R^(B×N×H)
```

Công thức:

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
\]

Đầu ra:

```text
H_attn ∈ R^(B×T×H)
```

Ý nghĩa:

- Mỗi bước thời gian âm học đóng vai trò một query.
- Query so sánh với toàn bộ token canonical.
- Kết quả là một vector canonical có trọng số cho từng bước thời gian audio.
- Multi-head attention cho phép học nhiều kiểu quan hệ audio--canonical song song.

Mô hình mặc định dùng 16 attention head. Số head được giảm nếu hidden dimension
không chia hết cho 16.

---

## Slide 10 — Feature Fusion

Mô hình không thay thế đặc trưng âm học bằng attention output. Hai biểu diễn được
ghép lại:

```text
H_concat = Concat(H_audio, H_attn)
```

Kích thước:

```text
H_concat ∈ R^(B×T×2H)
```

Fusion block:

```text
LayerNorm(2H)
→ Dropout
→ Linear(2H → H)
→ GELU
→ Dropout
```

Đầu ra:

```text
H_fused ∈ R^(B×T×H)
```

Ý nghĩa:

- \(H_{\text{audio}}\) giữ bằng chứng âm học trực tiếp.
- \(H_{\text{attn}}\) bổ sung thông tin từ canonical.
- Linear layer học cách phối hợp hai nguồn thay vì cộng chúng theo quy tắc cố định.

---

## Slide 11 — Classifier và CTC

Classifier:

```text
Linear(H → V)
```

Trong thí nghiệm:

```text
H = 768
V = 122
```

Logit đầu ra:

```text
Z ∈ R^(B×T×V)
```

CTC Loss nhận:

- log-probability trên từng bước thời gian;
- transcript token IDs;
- độ dài đầu ra hợp lệ;
- độ dài transcript thật.

CTC phù hợp vì:

- \(T\) lớn hơn \(N\);
- không có alignment giữa frame audio và âm vị;
- thứ tự các âm vị vẫn được bảo toàn.

Greedy decoding:

```text
Argmax theo từng frame
→ gộp token lặp liên tiếp
→ loại bỏ CTC blank
→ prediction
```

---

## Slide 12 — Tensor Flow qua mô hình

Ví dụ với:

```text
B = 2
T = 300
N = 12
H = 768
V = 122
```

| Giai đoạn | Kích thước tensor |
|---|---|
| Wav2Vec2 output | \(2 \times 300 \times 768\) |
| CNN output | \(2 \times 300 \times 768\) |
| Phonetic BiLSTM output | \(2 \times 300 \times 768\) |
| Canonical embedding | \(2 \times 12 \times 128\) |
| Canonical BiLSTM output | \(2 \times 12 \times 768\) |
| Cross-attention output | \(2 \times 300 \times 768\) |
| Concatenated features | \(2 \times 300 \times 1536\) |
| Fusion output | \(2 \times 300 \times 768\) |
| Classifier logits | \(2 \times 300 \times 122\) |

Điểm quan trọng:

- Cross-attention giữ nguyên độ dài query \(T\).
- Canonical có độ dài \(N\) khác audio nhưng vẫn kết hợp được qua attention.
- CTC chuyển chuỗi \(T\) logit thành chuỗi âm vị ngắn hơn.

---

## Slide 13 — Điểm cải tiến so với `old_model.py`

| Thành phần | Mô hình cũ | Mô hình mới |
|---|---|---|
| CNN âm học | Một Conv2D | Hai Conv1D |
| Residual connection | Không có | Có ở CNN và BiLSTM |
| Embedding canonical | `256 → 64` cố định | `V → 128` |
| Linguistic output | Chiếu cứng lên 2304 | Cùng hidden dimension với backbone |
| Attention | `kdim/vdim=2304` | Q, K, V cùng chiều \(H\) |
| Padding mask | Không có | Có |
| Feature fusion | Concat → classifier | LayerNorm → Linear → GELU |
| Vocab size | Mặc định 123 | Lấy động từ dữ liệu |
| Hidden dimension | Mặc định 768 | Lấy từ config backbone |

Ý nghĩa của thay đổi:

- Giảm các kích thước hard-code.
- Tăng khả năng sử dụng backbone và vocabulary khác.
- Xử lý padding canonical chính xác hơn.
- Bổ sung residual và normalization để hỗ trợ tối ưu.
- Fusion block cho phép học cách kết hợp audio với canonical.

Chưa có log huấn luyện đối chứng của `old_model.py`, nên chưa thể định lượng mức
cải thiện bằng thực nghiệm.

---

## Slide 14 — Huấn luyện và lựa chọn checkpoint

Cấu hình:

| Tham số | Giá trị |
|---|---:|
| Batch size | 2 |
| Gradient accumulation | 4 |
| Effective batch size | 8 |
| Learning rate | \(10^{-5}\) |
| Dropout | 0,2 |
| Epoch | 50 |
| Optimizer | AdamW |
| Loss | CTC Loss |

Quy trình:

```text
Forward
→ LogSoftmax
→ CTC Loss
→ Backward
→ Gradient accumulation
→ Gradient clipping
→ AdamW step
→ Scheduler step
```

Checkpoint được cập nhật khi `dev_wer` giảm.

Kết quả tốt nhất:

```text
Epoch index 43
Training loss = 0,320982
best_wer      = 0,049369 ≈ 4,94%
```

`dev_wer` trong notebook được tính trên token âm vị nên gần với PER trung bình theo
mẫu hơn WER trên từ.

---

## Slide 15 — Kết luận về kiến trúc

Kiến trúc được xây dựng quanh ba ý tưởng:

1. **Pretrained acoustic representation**
   - Wav2Vec2 trích xuất đặc trưng từ waveform.

2. **Dual-branch encoding**
   - CNN--BiLSTM biểu diễn audio.
   - Embedding--BiLSTM biểu diễn canonical.

3. **Audio-conditioned comparison**
   - Cross-attention liên kết mỗi bước thời gian audio với chuỗi canonical.
   - Fusion giữ cả bằng chứng âm học và thông tin canonical.
   - CTC dự đoán chuỗi âm vị không cần frame-level alignment.

Kết quả hiện tại cho thấy pipeline có thể huấn luyện và sinh checkpoint hoàn chỉnh.
Tuy nhiên, cần thêm:

- F1 và DER;
- PER cộng gộp toàn corpus;
- phép chia dữ liệu theo người nói;
- ablation study;
- so sánh thực nghiệm với `old_model.py`.

