# Báo cáo LaTeX

## Chỉnh thông tin cá nhân

Sửa duy nhất file `metadata.tex` để cập nhật đơn vị, sinh viên, mã số, lớp,
ngành và giảng viên hướng dẫn.

## Biên dịch

Mẫu sử dụng XeLaTeX để hỗ trợ tiếng Việt:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Có thể dùng VS Code với extension LaTeX Workshop và chọn recipe XeLaTeX.

## Nội dung còn cần bổ sung

- Logo chính thức và tên trường/khoa/viện.
- Thông tin sinh viên, giảng viên.
- Thống kê đầy đủ của bộ dữ liệu.
- Kết quả F1, PER, DER và baseline.
- Biểu đồ loss/WER và các ví dụ dự đoán.

Các vị trí cần điền được đánh dấu màu đỏ bằng lệnh `\placeholder{...}`.
