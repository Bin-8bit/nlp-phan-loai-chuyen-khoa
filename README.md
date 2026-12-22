# Phân lớp câu hỏi sức khỏe tiếng Việt theo chuyên khoa

Đồ án môn **Xử lý ngôn ngữ tự nhiên** – Trường Công nghệ và Thiết kế, Đại học Kinh tế TP. Hồ Chí Minh (UEH).
Đề tài số 21: *Text classification × Core or other application*.

Người bệnh hỏi đáp sức khỏe trực tuyến thường không biết nên khám chuyên khoa nào. Đồ án xây dựng mô hình đọc câu hỏi tiếng Việt và **gợi ý chuyên khoa phù hợp** (Nhi khoa, Da liễu, Tim mạch…), kèm một ứng dụng web đơn giản để dùng thử.

> Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ.

## Kết quả chính

| Mô hình | Vector hóa | Accuracy | F1-macro |
|---|---|---|---|
| **Logistic Regression** | TF-IDF | 0,832 | **0,834** |
| SVM | TF-IDF | 0,825 | 0,827 |
| MLP – học sâu (PyTorch) | TF-IDF | 0,827 | 0,823 |
| Naive Bayes | BoW | 0,804 | 0,804 |

Đánh giá trên tập test 1.397 câu hỏi, 13 chuyên khoa. Cả 4 mô hình dùng chung một cách vector hóa (BoW và TF-IDF tạo ở notebook 04) để so sánh công bằng. Chi tiết: `notebooks/06_so_sanh_danh_gia.ipynb`.

## Dữ liệu

- **Nguồn:** mục *Khám bệnh online* của [alobacsi.com](https://alobacsi.com/kham-benh-online) – câu hỏi của người bệnh, được bác sĩ xếp vào chuyên mục. robots.txt của website cho phép thu thập mục này; mỗi lần tải cách nhau 1 giây.
- **Thu thập:** lấy ngẫu nhiên 8.000 trong 46.915 câu hỏi bằng `urllib` + `BeautifulSoup` (như Lab 03) → 7.999 câu.
- **Gán nhãn:** gộp khoảng 45 chuyên mục của website thành các lớp chuyên khoa, bỏ chuyên mục chung chung và lớp dưới 150 câu → 5.377 câu; sau khi bỏ câu gần trùng còn **5.373 câu, 13 lớp**. Một mẫu ~390 câu được cả nhóm gán nhãn lại thủ công trên **Label Studio** để đo độ tin cậy của nhãn (Cohen's kappa).
- **Số câu theo lớp:** Tiêu hóa – Gan mật 678 · Nhi khoa 655 · Da liễu 578 · Cơ xương khớp 554 · Tai Mũi Họng 479 · Sản – Phụ khoa 453 · Thận – Tiết niệu – Nam khoa 409 · Hô hấp 373 · Răng Hàm Mặt 345 · Mắt 274 · Tim mạch 230 · Nội tiết 186 · Tâm lý – Tâm thần 159.
- **Quyền riêng tư:** tên, email, số điện thoại, chữ ký cuối câu dạng "(Tên, tuổi – nơi ở)" và tên bạn đọc được trang web nhắc trong tiêu đề ("nhắn bạn …") được xóa (hàm `an_danh`); tên người hỏi tự xưng hoặc ký trong câu được thay bằng `[tên]` (hàm `che_ten`). Cột `text_clean` có thể còn tên gọi trùng với từ thông dụng (ví dụ "bình", "hương"). Dữ liệu thô `data/raw/` và `data/interim/` **không** đưa lên GitHub; chỉ dữ liệu đã ẩn danh trong `data/processed/` được công bố. Dữ liệu chỉ dùng cho mục đích học tập.

## Cấu trúc thư mục

```
├── notebooks/
│   ├── 01_thu_thap_du_lieu.ipynb          # crawl câu hỏi (urllib + BeautifulSoup)
│   ├── 02_gan_nhan.ipynb                  # gán nhãn tự động, xuất mẫu cho Label Studio, Cohen's kappa
│   ├── 03_lam_sach_tien_xu_ly_EDA.ipynb   # ẩn danh, bỏ trùng (Levenshtein), tiền xử lý, EDA, wordcloud
│   ├── 04_vector_hoa.ipynb                # chia train/test 80/20, BoW và TF-IDF dùng chung
│   ├── 05a_mo_hinh_NaiveBayes.ipynb
│   ├── 05b_mo_hinh_LogisticRegression.ipynb
│   ├── 05c_mo_hinh_SVM.ipynb
│   ├── 05d_mo_hinh_MLP.ipynb              # học sâu với PyTorch
│   ├── 06_so_sanh_danh_gia.ipynb          # so sánh 4 mô hình, phân tích lỗi
│   └── tien_xu_ly.py                      # hàm ẩn danh + tiền xử lý dùng chung (notebook và app)
├── app/app.py                             # ứng dụng web Streamlit "Hỏi khoa nào?"
├── data/
│   ├── raw/          # dữ liệu crawl (không đưa lên GitHub)
│   ├── interim/      # dữ liệu đã gán nhãn, chưa ẩn danh (không đưa lên GitHub)
│   ├── annotation/   # mẫu gán nhãn thủ công cho Label Studio, tập vàng
│   └── processed/    # dữ liệu sạch, train/test, ma trận BoW/TF-IDF
├── models/           # bộ vector hóa và 4 mô hình đã huấn luyện
└── results/
    ├── figures/      # hình do notebook vẽ (EDA, ma trận nhầm lẫn, so sánh mô hình)
    └── tables/       # bảng kết quả, dự đoán trên tập test
```

## Cài đặt

Python 3.11 trở lên (đã chạy thử trên Python 3.13, Windows).

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # nếu chưa có torch
```

## Cách chạy

**Chạy ứng dụng** (dùng mô hình đã huấn luyện sẵn trong `models/`), từ thư mục gốc:

```bash
streamlit run app/app.py
```

Nhập câu hỏi → ứng dụng gợi ý 3 chuyên khoa kèm xác suất và các từ khóa nhận diện; có thể chọn 1 trong 4 mô hình.

**Chạy lại toàn bộ quy trình:** mở thư mục `notebooks/` và chạy lần lượt:

| Thứ tự | Notebook | Đầu ra chính | Thời gian (tham khảo) |
|---|---|---|---|
| 1 | 01_thu_thap_du_lieu | `data/raw/alobacsi_raw.csv` | ~4 giờ (8.000 trang, nghỉ 1 giây/trang) |
| 2 | 02_gan_nhan | `data/interim/labeled.csv`, file gán nhãn | < 1 phút |
| 3 | 03_lam_sach_tien_xu_ly_EDA | `data/processed/clean.csv`, hình EDA | ~1,5 phút |
| 4 | 04_vector_hoa | train/test, ma trận, bộ vector hóa | < 1 phút |
| 5 | 05a → 05d (độc lập với nhau) | `models/*`, `results/tables/ket_qua_*.csv` | 1–3 phút mỗi notebook |
| 6 | 06_so_sanh_danh_gia | bảng và hình chương 3 | < 1 phút |

Notebook 01 lưu sau mỗi 100 câu; nếu bị dừng giữa chừng, chạy lại sẽ tự bỏ qua các câu đã lấy. Khi `data/raw/alobacsi_raw.csv` đã đủ câu hỏi, notebook không tải lại.

**Gán nhãn thủ công (notebook 02, mục 7):** mỗi thành viên `pip install label-studio` → `label-studio start` → tạo project với cấu hình in trong notebook → import `data/annotation/can_gan_nhan_TVx.csv` → gán nhãn → export CSV thành `data/annotation/da_gan_nhan_TVx.csv` → chạy lại mục 7.3 của notebook 02 và notebook 06.

## Phân công nhiệm vụ

Mỗi thành viên phụ trách một phần dữ liệu **và** một mô hình phân lớp.

| Thành viên | Phần dữ liệu / ứng dụng | Mô hình phân lớp | Mục báo cáo |
|---|---|---|---|
| TV1 – Nguyễn Minh Nhựt – 31241024651 | Thu thập dữ liệu, gán nhãn (notebook 01, 02) | Naive Bayes (05a) | 2.1.4, 2.2.1, 2.2.2 |
| TV2 – Nguyễn Đăng Khoa – 31241024290 | Ẩn danh, làm sạch, tiền xử lý, EDA (notebook 03, `tien_xu_ly.py`) | Logistic Regression (05b) | 2.1.1, 2.1.2, 2.1.5, 2.2.3, 2.2.4 |
| TV3 – Nguyễn Huỳnh Hải Đăng – 31241021967 | Vector hóa dùng chung, so sánh tổng hợp (notebook 04, 06) | SVM (05c) | 2.1.3, 2.1.6, 2.3, 3.1, 3.2 |
| TV4 – Bùi Tuấn Minh – 31241022091 | Ứng dụng web (`app/app.py`) | MLP – học sâu (05d) | 2.1.7, 3.3 |
| Cả nhóm | Gán nhãn thủ công trên Label Studio (~97 câu/người) | | Chương 1, Chương 4 |

## Công cụ

Python · pandas · urllib + BeautifulSoup · underthesea · NLTK · scikit-learn · PyTorch · matplotlib · wordcloud · Label Studio · Streamlit.

## Tài liệu tham khảo chính

- Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft).
- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
- Raschka, S., Liu, Y., & Mirjalili, V. (2022). *Machine Learning with PyTorch and Scikit-Learn*. Packt.
- Bài giảng và case study NLP_News của học phần Xử lý ngôn ngữ tự nhiên, UEH.
