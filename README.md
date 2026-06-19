# MDD Framework

Framework huấn luyện và suy luận cho bài toán **Mispronunciation Detection and
Diagnosis (MDD)** ở cấp độ âm vị. Mô hình kết hợp:

- pretrained Wav2Vec2;
- CNN và BiLSTM để mã hóa đặc trưng âm học;
- BiLSTM để mã hóa chuỗi âm vị chuẩn (`canonical`);
- cross-attention để kết hợp audio với canonical;
- CTC Loss để dự đoán chuỗi âm vị.

Hai notebook Kaggle là các chương trình độc lập, có thể chạy mà không cần import
các file Python còn lại trong repository:

- `mdd_kaggle_train.ipynb`: chia dữ liệu, tạo vocabulary, huấn luyện và xuất checkpoint;
- `mdd_kaggle_inference.ipynb`: tải checkpoint và tạo file dự đoán.

## Cấu trúc repository

```text
.
├── mdd_kaggle_train.ipynb       # Huấn luyện trên Kaggle
├── mdd_kaggle_inference.ipynb   # Suy luận trên Kaggle
├── model.py                     # Kiến trúc model dùng trong pipeline Python
├── old_model.py                 # Phiên bản kiến trúc cũ
├── dataset.py                   # Dataset và collate function
├── trainer.py                   # Training, validation và inference
├── evaluate.py                  # Tính F1, PER và DER
├── utils.py                     # Vocabulary và hàm hỗ trợ
└── report/                      # Báo cáo LaTeX và ghi chú thuyết trình
```

## 1. Định dạng dữ liệu

Notebook training cần file metadata `train_phones.csv` với tối thiểu các cột:

| Cột | Nội dung |
|---|---|
| `path` | Đường dẫn tương đối hoặc tuyệt đối tới audio |
| `canonical` | Chuỗi âm vị chuẩn, phân cách bằng khoảng trắng |
| `transcript` | Chuỗi âm vị thực tế, phân cách bằng khoảng trắng |

Ví dụ:

```csv
path,canonical,transcript
audio_data/train/sample_001.wav,t eh s t,t eh s
```

Audio được đọc bằng Librosa và lấy mẫu lại ở 16 kHz.

Cấu trúc dataset gợi ý:

```text
MDD-Challenge-2025-training-set/
├── metadata/
│   └── train_phones.csv
└── audio_data/
    └── train/
        ├── sample_001.wav
        └── ...
```

## 2. Huấn luyện trên Kaggle

### Bước 1: Tạo Kaggle Notebook

1. Upload `mdd_kaggle_train.ipynb` lên Kaggle.
2. Thêm dataset huấn luyện vào mục **Input**.
3. Trong **Notebook options**:
   - chọn GPU accelerator;
   - bật Internet để tải pretrained backbone và package.

Notebook đã được chạy với GPU Tesla P100 16 GB.

### Bước 2: Kiểm tra cấu hình

Chỉnh class `CFG` trong notebook:

```python
class CFG:
    pretrained_model = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    metadata_path = "/kaggle/input/.../metadata/train_phones.csv"
    checkpoint_dir = "/kaggle/working/checkpoint_mdd"
    work_dir = "/kaggle/working/mdd_work"
```

Các siêu tham số chính:

```python
batch_size = 2
grad_accum_steps = 4
learning_rate = 1e-5
num_epoch = 50
eval_start_epoch = 5
dev_ratio = 0.1
seed = 42
```

Nếu `metadata_path` không tồn tại, notebook sẽ tìm file
`**/metadata/train_phones.csv` bên dưới `/kaggle/input`.

### Bước 3: Cài môi trường

Cell đầu tiên cài PyTorch CUDA 11.8 và phiên bản Transformers tương thích.

Sau lần cài package đầu tiên, nếu notebook hiển thị:

```text
If torch was just replaced in this run, restart the Kaggle session once,
then Run All again.
```

hãy chọn **Restart session**, sau đó chạy lại toàn bộ notebook.

### Bước 4: Chạy training

Notebook thực hiện:

1. đọc `train_phones.csv`;
2. xáo trộn dữ liệu với seed 42;
3. chia 90% train và 10% dev;
4. xây dựng vocabulary từ `canonical` và `transcript`;
5. tạo DataLoader và audio augmentation;
6. tải pretrained backbone;
7. huấn luyện bằng CTC Loss;
8. đánh giá trên tập dev;
9. lưu checkpoint có `dev_wer` thấp nhất.

Với dữ liệu trong lần chạy đã lưu:

```text
Tổng số mẫu: 3180
Train:       2862
Dev:         318
Vocab size:  122
```

Kết quả tốt nhất được ghi nhận:

```text
Epoch index: 43
best_wer:    0.0493689803
```

`dev_wer` trong notebook được tính trên token âm vị, vì vậy gần với PER trung bình
theo mẫu hơn WER trên từ.

### Bước 5: Tải checkpoint

Checkpoint tốt nhất:

```text
/kaggle/working/checkpoint_mdd/checkpoint_wl.pth
```

Checkpoint chứa:

```python
{
    "model_state_dict": ...,
    "vocab": ...,
    "cfg": ...,
    "epoch": ...,
    "train_loss": ...,
    "best_wer": ...,
}
```

Notebook cũng lưu:

```text
/kaggle/working/checkpoint_mdd/vocab_mdd2025.json
/kaggle/working/mdd_checkpoint.zip
```

Tải `mdd_checkpoint.zip` về máy hoặc tạo một Kaggle Dataset từ thư mục checkpoint
để sử dụng cho notebook inference.

## 3. Suy luận trên Kaggle

### Bước 1: Chuẩn bị Input

Notebook inference cần:

1. metadata của tập cần dự đoán;
2. thư mục checkpoint từ notebook training;
3. quyền truy cập Internet để tải lại pretrained backbone.

Metadata cần tối thiểu:

| Cột | Bắt buộc |
|---|---|
| `id` | Khuyến nghị |
| `path` | Có |
| `canonical` | Có |
| `transcript` | Không; chỉ cần nếu muốn tính lỗi |

Thêm dataset chứa checkpoint vào Kaggle Input, ví dụ:

```text
mdd_checkpoint/
├── checkpoint_wl.pth
└── vocab_mdd2025.json
```

### Bước 2: Chỉnh đường dẫn

Trong `mdd_kaggle_inference.ipynb`, cập nhật:

```python
PUBLIC_TEST_CSV = "/kaggle/input/.../metadata/private_test_submission.csv"
CHECKPOINT_PATH = "/kaggle/input/.../mdd_checkpoint/checkpoint_wl.pth"
VOCAB_PATH = "/kaggle/input/.../mdd_checkpoint/vocab_mdd2025.json"
```

Nếu đường dẫn cấu hình không tồn tại, notebook sẽ tìm các file tương ứng bên dưới
`/kaggle/input`.

### Bước 3: Chạy notebook

1. Chọn GPU và bật Internet.
2. Chạy cell cài dependency.
3. Restart session nếu PyTorch vừa được thay thế.
4. Chọn **Run All**.

Notebook sẽ:

1. tải checkpoint và cấu hình training;
2. khởi tạo đúng pretrained backbone;
3. đọc audio và canonical;
4. chạy model theo batch;
5. greedy CTC decoding;
6. ghi kết quả ra CSV.

### Bước 4: Lấy kết quả

Các file đầu ra:

```text
/kaggle/working/results.csv
/kaggle/working/prediction.zip
```

Định dạng `results.csv`:

```csv
id,predict
sample_001,t eh s
sample_002,k ae t
```

Notebook đã xử lý thành công 856 mẫu trong lần chạy inference được lưu.

Nếu metadata không có `transcript`, notebook chỉ tạo prediction và không thể tính
F1, PER hoặc DER.

## 4. Đánh giá F1, PER và DER

Để chạy `evaluate.py`, cần:

- file ground truth có `canonical` và `transcript`;
- file prediction có `predict`;
- hai file có cùng số dòng và cùng thứ tự mẫu.

```bash
python evaluate.py ground_truth.csv results.csv
```

Chỉ có `results.csv` từ private test thì không đủ để tính các chỉ số vì không có
nhãn `transcript`.

## 5. Lưu ý

- Notebook training và inference phải dùng cùng checkpoint và vocabulary.
- Không sử dụng `vocab.json` ở thư mục gốc thay cho `vocab_mdd2025.json` của
  checkpoint Kaggle.
- Hai notebook dùng class `MDDModel` độc lập; checkpoint này không được tải trực
  tiếp bằng class `PL` trong `model.py` nếu chưa chuyển đổi tên khóa.
- Dữ liệu train/dev hiện được chia ngẫu nhiên theo mẫu, chưa chia theo người nói.
- Không commit dataset, audio hoặc checkpoint lớn vào GitHub.
