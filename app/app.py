"""Ứng dụng "Hỏi khoa nào?" – gợi ý chuyên khoa cho câu hỏi sức khỏe.

Chạy từ thư mục gốc đồ án:  streamlit run app/app.py
Mục báo cáo: 3.3 · Phụ trách: TV4
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch
from torch import nn

GOC = Path(__file__).resolve().parents[1]
sys.path.append(str(GOC / "notebooks"))
from tien_xu_ly import tien_xu_ly  # noqa: E402  (dùng chung hàm tiền xử lý với lúc huấn luyện)

TEN_MO_HINH = {"logistic_regression": "Logistic Regression", "naive_bayes": "Naive Bayes",
               "svm": "SVM", "mlp": "MLP (PyTorch)"}
CAU_MAU = [
    "Bé nhà em 2 tuổi bị sốt cao, ho nhiều và chảy nước mũi 3 ngày nay, có cần đi khám không ạ?",
    "Tôi bị đau dạ dày, ợ chua và đầy bụng sau khi ăn, kéo dài gần 1 tháng.",
    "Mắt em bị đỏ, ngứa và chảy nước mắt liên tục, nhìn mờ hơn trước.",
    "Em mang thai tuần thứ 10, thỉnh thoảng đau bụng dưới và ra ít máu.",
    "Gần đây tôi hay bị nổi mẩn đỏ, ngứa khắp người sau khi tắm.",
]


@st.cache_resource
def tai_mo_hinh():
    """Đọc 2 bộ vector hóa và 4 mô hình đã lưu ở các notebook 04–05."""
    vector_hoa = {"BoW": joblib.load(GOC / "models/vectorizer_bow.joblib"),
                  "TF-IDF": joblib.load(GOC / "models/vectorizer_tfidf.joblib")}
    mo_hinh = {}
    for key in ["logistic_regression", "naive_bayes", "svm"]:
        mo_hinh[key] = joblib.load(GOC / f"models/{key}.joblib")          # {"mo_hinh", "vector_hoa"}

    luu = torch.load(GOC / "models/mlp.pt")                                 # cùng kiến trúc với notebook 05d
    mlp = nn.Sequential(nn.Linear(len(vector_hoa[luu["vector_hoa"]].vocabulary_), luu["tham_so"]["so_no_ron"]),
                        nn.ReLU(), nn.Dropout(luu["tham_so"]["dropout"]), nn.Linear(luu["tham_so"]["so_no_ron"], len(luu["cac_lop"])))
    mlp.load_state_dict(luu["trong_so"])
    mlp.eval()
    mo_hinh["mlp"] = {"mo_hinh": mlp, "vector_hoa": luu["vector_hoa"], "cac_lop": luu["cac_lop"]}

    mac_dinh = GOC / "models/mo_hinh_ung_dung.txt"
    key_mac_dinh = mac_dinh.read_text(encoding="utf-8").strip() if mac_dinh.exists() else "logistic_regression"
    return vector_hoa, mo_hinh, key_mac_dinh


def du_doan(cau_hoi, key, vector_hoa, mo_hinh):
    """Trả về (danh sách lớp, điểm từng lớp, có phải xác suất không, vector câu hỏi, tên vector hóa)."""
    m = mo_hinh[key]
    ten_vec = m["vector_hoa"]
    x = vector_hoa[ten_vec].transform([tien_xu_ly(cau_hoi)])
    if key == "mlp":
        with torch.no_grad():
            diem = torch.softmax(m["mo_hinh"](torch.tensor(x.toarray(), dtype=torch.float32)), dim=1).numpy()[0]
        return m["cac_lop"], diem, True, x, ten_vec
    if key == "svm":                                    # SVC không có xác suất → dùng điểm quyết định
        return list(m["mo_hinh"].classes_), m["mo_hinh"].decision_function(x)[0], False, x, ten_vec
    return list(m["mo_hinh"].classes_), m["mo_hinh"].predict_proba(x)[0], True, x, ten_vec


def tu_khoa(x, ten_vec, vector_hoa, so_tu=6):
    """Những từ trong câu hỏi có trọng số lớn nhất trong vector đặc trưng."""
    hang = x.toarray()[0]
    tu_vung = vector_hoa[ten_vec].get_feature_names_out()
    return [tu_vung[i].replace("_", " ") for i in hang.argsort()[::-1][:so_tu] if hang[i] > 0]


# ------------------------------------------------------------------ giao diện
st.set_page_config(page_title="Hỏi khoa nào?", page_icon="🩺")
st.title("🩺 Hỏi khoa nào?")
st.write("Nhập câu hỏi sức khỏe của bạn, ứng dụng sẽ gợi ý **3 chuyên khoa phù hợp nhất**.")

vector_hoa, mo_hinh, key_mac_dinh = tai_mo_hinh()
ds_key = list(TEN_MO_HINH)
key = st.selectbox("Mô hình", ds_key, index=ds_key.index(key_mac_dinh), format_func=TEN_MO_HINH.get)

mau = st.selectbox("Hoặc chọn một câu hỏi mẫu", ["(tự nhập)"] + CAU_MAU)
cau_hoi = st.text_area("Câu hỏi", value="" if mau == "(tự nhập)" else mau, height=120,
                       placeholder="Ví dụ: Bé nhà em 3 tuổi bị ho có đờm và sốt 2 ngày nay…")

if st.button("Gợi ý chuyên khoa", type="primary"):
    if len(cau_hoi.split()) < 3:
        st.warning("Vui lòng nhập câu hỏi dài hơn (ít nhất vài từ mô tả triệu chứng).")
    else:
        cac_lop, diem, la_xac_suat, x, ten_vec = du_doan(cau_hoi, key, vector_hoa, mo_hinh)
        if x.nnz == 0:
            st.warning("Câu hỏi không chứa từ nào mô hình đã học. Hãy mô tả rõ triệu chứng hơn.")
        else:
            top3 = np.argsort(diem)[::-1][:3]
            st.subheader("Chuyên khoa gợi ý")
            for hang, i in enumerate(top3, 1):
                if la_xac_suat:
                    st.write(f"**{hang}. {cac_lop[i]}** – {diem[i]:.0%}")
                    st.progress(float(diem[i]))
                else:
                    st.write(f"**{hang}. {cac_lop[i]}** – điểm {diem[i]:.2f}")
            if la_xac_suat and diem[top3[0]] < 0.4:
                st.info("Mô hình chưa chắc chắn. Bạn nên mô tả thêm triệu chứng hoặc khám Nội tổng quát trước.")
            st.caption("Từ khóa nhận diện: " + ", ".join(tu_khoa(x, ten_vec, vector_hoa)))

st.divider()
st.caption("⚠️ Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. "
           "Đồ án môn Xử lý ngôn ngữ tự nhiên – UEH.")
