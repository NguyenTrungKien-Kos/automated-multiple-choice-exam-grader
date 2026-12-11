# Automated Multiple-Choice Exam Grader (OMR)

Hệ thống chấm điểm trắc nghiệm tự động sử dụng **Xử lý ảnh (Optical Mark Recognition - OMR)** với Python và OpenCV.

## Tính năng dự kiến
- Phát hiện 4 góc phiếu và biến đổi phối cảnh (Perspective Transform) để nắn thẳng ảnh chụp nghiêng.
- Phân ngưỡng thích nghi (Adaptive Threshold) và chia lưới tọa độ từng ô đáp án.
- Tính mật độ điểm ảnh tô để nhận diện đáp án (hỗ trợ phát hiện bỏ trống, tô nhiều đáp án).
- Xuất ảnh kết quả trực quan (đúng/sai) và bảng điểm chi tiết ra file Excel (`.xlsx`).
- Giao diện web demo bằng Streamlit.

## Công nghệ sử dụng
- Python 3.14+
- OpenCV (`opencv-python`), NumPy, Pillow, Matplotlib
- Pandas, OpenPyXL
- Streamlit, ReportLab
