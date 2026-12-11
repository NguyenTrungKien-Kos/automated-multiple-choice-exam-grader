# Hệ thống Chấm điểm Trắc nghiệm Tự động (OMR)

Hệ thống chấm điểm phiếu trắc nghiệm tự động bằng **Thị giác máy tính (Computer Vision / Optical Mark Recognition)** viết bằng Python, OpenCV và Streamlit. Hỗ trợ cả **ảnh scan phẳng**, **ảnh chụp điện thoại** (nghiêng phối cảnh, xoay 0°/90°/180°/270°, ánh sáng không đều/bóng đổ) và **file PDF nhiều trang**, đi kèm **chế độ hiển thị toàn bộ 8 bước xử lý ảnh trung gian** phục vụ học thuật và báo cáo đồ án.

---

## Tính năng chính

- **Đa dạng mẫu phiếu chuẩn (12 biến thể):**
  - Số câu: `20`, `30`, `40`, `50` câu.
  - Loại đáp án: **4 đáp án (`A, B, C, D`)**, **3 đáp án (`A, B, C`)**, và **Đúng / Sai (`Đ, S`)**.
  - Đọc **Số báo danh (SBD — 6 chữ số)** và **Mã đề (3 chữ số)** bằng lưới ô tô OMR.
  - Tự sinh mẫu phiếu trắng chuẩn A4 (`.pdf` qua ReportLab và `.png` 300 DPI qua Pillow) khớp 1:1 với tọa độ schema.
  - Kiến trúc **Template Config linh hoạt (`OMRTemplate` JSON)** — dễ dàng nạp thêm mẫu phiếu ngoài qua file `.json`.
- **Xử lý ảnh bền vững ngoài thực tế:**
  - Nạp ảnh `.jpg`, `.jpeg`, `.png` (tự xử lý xoay theo metadata EXIF) và `.pdf` nhiều trang (`pymupdf`).
  - Khử bóng đổ & cân bằng sáng (Morphological Background Division + CLAHE), lọc nhiễu, kiểm tra độ nét (`Laplacian variance`).
  - Bắt 4 góc lai: ưu tiên nhận diện **4 dấu vuông đồng tâm (`RETR_TREE`)** và tự động dự phòng sang **khung viền ngoài (`Canny` + `approxPolyDP`)**.
  - Tự động nhận diện chiều xoay (`0°`, `90°`, `180°`, `270°`) và nắn thẳng phối cảnh.
- **Logic chấm điểm lai thông minh:**
  - Kết hợp ngưỡng cố định và ngưỡng tương đối: đọc tốt **bút chì nhạt** lẫn **bút bi đậm**, phát hiện câu bỏ trống (`BLANK`), quá mờ (`TOO_FAINT`), tô trùng (`MULTIPLE`), và ưu tiên ô tô đậm khi thí sinh tẩy ô cũ chưa sạch hoàn toàn.
  - Hiển thị đồng thời **Thang điểm 10**, **Thang điểm 100**, và **Số câu đúng**.
- **Quản lý đáp án & Xuất báo cáo:**
  - Nhập đáp án chuẩn trực tiếp hoặc tải file `.csv` / `.xlsx` (hỗ trợ **nhiều Mã đề** trong cùng 1 đợt chấm).
  - Xử lý hàng loạt chịu lỗi (ảnh quá mờ hoặc mất góc được ghi nhận `ERROR` riêng biệt, không làm gián đoạn các bài khác).
  - Xuất báo cáo **Excel `.xlsx` 3 sheet** kèm tô màu trực quan và biểu đồ thống kê.
- **Giao diện Web 1 màn hình (PC & Điện thoại):**
  - Responsive trên cả máy tính và điện thoại, hỗ trợ **quét trực tiếp qua Camera**, thanh trượt tinh chỉnh tham số CV, nút **demo 1 chạm** bằng bộ ảnh mẫu `samples/`, và công tắc hiển thị 8 bước trung gian.

---

## Kiến trúc & Cấu trúc thư mục

```text
automated-multiple-choice-exam-grader/
├── .github/workflows/ci.yml        # GitHub Actions CI (compileall + pytest)
├── .streamlit/config.toml          # Cấu hình server LAN, giới hạn upload & theme
├── src/
│   ├── config.py                   # OMRConfig dataclass & các tham số mặc định
│   ├── exceptions.py               # Hệ thống exception có cấu trúc (OMRError, ...)
│   ├── templates/
│   │   ├── schema.py               # OMRTemplate schema, load/save JSON & validation
│   │   ├── presets.py              # Công thức sinh 12 preset (20/30/40/50 câu × 4/3/Đ-S)
│   │   └── sheet_generator.py      # Trình sinh phiếu trắng PDF (ReportLab) & PNG
│   ├── core/
│   │   ├── preprocessing.py        # Chuẩn hóa kích thước, kiểm tra mờ, khử bóng & CLAHE
│   │   ├── perspective.py          # Bắt 4 góc lai (Fiducial + Outer Frame) & warp
│   │   ├── orientation.py          # Tự xoay đúng chiều 0°/90°/180°/270°
│   │   ├── bubble_reader.py        # Khử nền cục bộ, adaptive threshold, căn chỉnh vi mô & đo lõi ô
│   │   ├── grader.py               # Logic chấm lai, giải mã SBD/Mã đề, tính 3 thang điểm
│   │   ├── visualizer.py           # Vẽ kết quả khoanh màu & tổng hợp bundle 8 bước trung gian
│   │   └── pipeline.py             # Điều phối end-to-end 1 ảnh & batch chịu lỗi
│   ├── io/
│   │   ├── image_loader.py         # Đọc JPG/JPEG/PNG (kèm EXIF) & render PDF nhiều trang
│   │   ├── answer_key.py           # Parse đáp án chuẩn từ text, CSV, XLSX (nhiều mã đề)
│   │   └── excel_exporter.py       # Xuất file Excel 3 sheet + tô màu + biểu đồ
│   └── ui/
│       ├── styles.py               # CSS responsive tối giản cho PC & Mobile
│       └── helpers.py              # Tiện ích định dạng bảng, nạp demo & map tham số UI
├── templates_configs/              # 12 file JSON cấu hình mẫu phiếu chuẩn
├── samples/                        # Bộ ảnh mẫu (scan, phone-sim, hard cases, lỗi, PDF) & đáp án
├── tests/                          # Bộ kiểm thử tự động pytest
├── app.py                          # Trang web Streamlit tối giản 1 màn hình
├── run_app.ps1                     # Script khởi chạy kèm Local URL, LAN URL & hướng dẫn HTTPS
└── requirements.txt                # Danh sách thư viện Python cố định
```

---

## Pipeline 8 bước xử lý ảnh (Academic CV Pipeline)

Khi bật công tắc **"Hiển thị toàn bộ các bước xử lý ảnh trung gian"** trên giao diện web (hoặc đặt `collect_debug_images=True` trong `OMRConfig`), hệ thống lưu và hiển thị tuần tự 8 bước:

1. **Ảnh gốc (`Original`):** Ảnh đầu vào sau khi đọc từ JPG/PNG (đã chuẩn hóa EXIF) hoặc render từ trang PDF, được resize về kích thước làm việc chuẩn (`working_max_dim`).
2. **Ảnh xám & Khử bóng (`Grayscale & Shadow Removal`):** Chuyển ảnh xám, ước lượng nền chiếu sáng bằng `Morphological Closing` với kernel lớn (`shadow_morph_kernel_size`), chia chuẩn hóa cường độ sáng để triệt tiêu bóng đổ, tăng tương phản cục bộ bằng `CLAHE` và lọc nhiễu bằng `GaussianBlur`. Kiểm tra độ nét bằng phương sai `Laplacian`.
3. **Nhị phân / Biên cạnh tìm góc (`Edges / Adaptive Threshold`):** Ảnh nhị phân thích nghi (hoặc biên cạnh Canny ở nhánh fallback) phục vụ tách đường bao.
4. **Đường bao 4 góc được chọn (`4-Corner Contours`):**
   - *Chiến lược ưu tiên (`hybrid_fiducial`):* Dò cây đường bao `RETR_TREE` để tìm 4 dấu vuông đồng tâm đen–trắng–đen ở 4 góc phiếu.
   - *Chiến lược dự phòng (`outer_frame`):* Nếu không tìm đủ 4 dấu định vị, dùng `Canny` + đóng hình thái + `approxPolyDP` tìm khung viền chữ nhật lớn nhất.
5. **Ảnh sau Biến đổi phối cảnh (`Perspective Warped`):** Sắp xếp 4 đỉnh `[TL, TR, BR, BL]` và áp dụng `cv2.getPerspectiveTransform` + `cv2.warpPerspective` để duỗi phẳng tờ phiếu về kích thước chuẩn `canonical_size`.
6. **Ảnh sau Tự xoay đúng chiều (`Orientation Corrected`):** Kiểm tra dấu hiệu bất đối xứng góc Trên–Trái + thanh định chuẩn phía trên (hoặc mật độ nội dung vùng tiêu đề ở chế độ fallback) qua 4 phép xoay `0°/90°/180°/270°` để đưa phiếu về đúng chiều đứng `0°`.
7. **Ảnh nhị phân vùng tô & Lưới tọa độ (`Bubble Grid & Threshold`):** Khử nền cục bộ lần 2, nhị phân hóa `adaptiveThreshold(..., THRESH_BINARY_INV)`, căn chỉnh vi mô tâm lưới (`micro_align_max_shift_px`) và lấy mẫu bên trong lõi ô tròn (`inner_mask_ratio`) để loại bỏ đường viền đen và giảm ảnh hưởng ký tự `A/B/C/D` in mờ bên trong.
8. **Ảnh kết quả chấm điểm (`Final Graded Sheet`):** Áp dụng logic chấm lai tính điểm, khoanh màu trực quan (Xanh lá: đúng, Đỏ: sai, Xanh dương: đáp án đúng, Vàng: bỏ trống/quá mờ, Cam: tô trùng) và vẽ banner tổng kết ở đầu phiếu.

---

## Hướng dẫn Cài đặt & Khởi chạy

### 1. Cài đặt môi trường
Yêu cầu Python 3.11+ (khuyến nghị Python 3.14). Chạy trong PowerShell tại thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Chạy ứng dụng Web trên PC & Điện thoại

Cách nhanh nhất trên Windows (tự dò và hiển thị cả **Local URL** lẫn **LAN Network URL**):

```powershell
.\run_app.ps1
```

Hoặc chạy trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

#### Sử dụng trên Điện thoại (Mobile)
- **Cùng mạng Wi-Fi (HTTP LAN):** Mở địa chỉ `LAN Network URL` (dạng `http://<IP-máy-tính>:8501`) được `run_app.ps1` in ra trên trình duyệt điện thoại. Ở chế độ **"Tải ảnh / PDF hàng loạt"**, bạn có thể bấm chọn file → chọn **Camera** để chụp và chấm trực tiếp qua HTTP.
- **Quét live Camera (`st.camera_input`):** Các trình duyệt iOS Safari / Android Chrome yêu cầu kết nối **HTTPS** để cấp quyền truy cập live camera (`getUserMedia`). Nếu muốn dùng tab **"Quét bằng Camera"** trực tiếp trên điện thoại, hãy mở thêm 1 terminal khác và tạo HTTPS tunnel:
  ```powershell
  cloudflared tunnel --url http://localhost:8501
  # hoặc:
  ngrok http 8501
  ```
  Sau đó mở đường dẫn `https://...` được cung cấp trên điện thoại.

> **Lưu ý nhanh:** Nếu chưa có sẵn ảnh bài làm, hãy nhấn nút **"🚀 Dùng bộ ảnh mẫu có sẵn"** trên giao diện web để chấm thử ngay bộ `samples/` (gồm ảnh scan, ảnh giả lập chụp điện thoại xoay/nghiêng/bóng đổ, ca khó, PDF 2 trang và ảnh lỗi).

---

## Cấu trúc Báo cáo Excel 3 Sheet

File `.xlsx` xuất ra từ hệ thống gồm 3 sheet:

1. **`Bang_Diem_Tong_Hop`**: Danh sách từng bài/trang gồm `STT`, `Ten_File`, `Trang`, `SBD`, `Ma_De`, `Trang_Thai` (`OK` / `ERROR`), `Ly_Do_Loi`, `So_Cau_Dung`, `So_Cau_Sai`, `Bo_Trong`, `To_Trung`, `Diem_Thang_10`, `Diem_Thang_100`, `Ty_Le_Dung_%`. Các dòng lỗi được tô nền đỏ nhạt để dễ lọc.
2. **`Chi_Tiet_Tung_Cau`**: Chi tiết đáp án thí sinh chọn theo từng câu `Cau_1 ... Cau_N` kèm dòng đối chiếu đáp án chuẩn theo mã đề; tự động tô màu nền ô theo trạng thái (Xanh lá: Đúng, Đỏ: Sai, Vàng: Trống/Quá mờ, Cam: Tô trùng).
3. **`Thong_Ke_De_Thi`**:
   - Bảng tổng quan đợt chấm (tổng bài, thành công, lỗi, điểm trung bình, cao nhất, thấp nhất, trung vị, độ lệch chuẩn).
   - Bảng phân tích tỷ lệ làm đúng từng câu hỏi.
   - 2 biểu đồ cột (`BarChart`): phân phối điểm thang 10 và tỷ lệ làm đúng theo từng câu.

---

## Thêm mẫu phiếu mới qua JSON Config

Toàn bộ tọa độ mẫu phiếu đều được tách khỏi code thuật toán thông qua `OMRTemplate` ([schema.py](src/templates/schema.py)) với tọa độ chuẩn hóa trong khoảng `[0.0, 1.0]` theo `canonical_size`.

Để thêm một mẫu phiếu mới:
1. Sao chép một file chuẩn trong `templates_configs/` (ví dụ `templates_configs/omr_20q_4_options.json`).
2. Cập nhật `template_id`, `name`, `canonical_size`, vị trí 4 góc (`corner_spec`), dấu định hướng (`orientation_spec`), vùng `student_id_block`, `exam_code_block` và danh sách `question_blocks` (`start_q`, `end_q`, `options`, `origin_x`, `origin_y`, `col_spacing`, `row_spacing`, `bubble_radius`).
3. Lưu file `.json` mới và tải lên ngay trên giao diện web qua tùy chọn **"Dùng file JSON mẫu phiếu tùy chỉnh"** (hoặc nạp trong code bằng `load_template_json()`). Hệ thống tự kiểm tra ràng buộc không chồng chéo và đúng phạm vi kích thước trước khi chấm.

---

## Chạy Kiểm thử Tự động (Pytest)

Kiểm tra cú pháp và toàn bộ unit/integration tests:

```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests app.py
.\.venv\Scripts\python.exe -m pytest -v
```
