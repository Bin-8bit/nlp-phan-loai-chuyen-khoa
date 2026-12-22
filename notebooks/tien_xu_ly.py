"""Hàm tiền xử lý tiếng Việt dùng chung cho notebook 03, các notebook mô hình và ứng dụng.

Giải thích từng bước ở notebook 03, mục 4. Phụ trách: TV2.
"""
import re
import unicodedata
from underthesea import word_tokenize

# Cụm xã giao đầu/cuối câu hỏi: câu nào cũng có nên không giúp phân loại
CUM_XA_GIAO = ["ảnh bạn đọc gửi alobacsi", "chào alobacsi", "alobacsi ơi", "chào bác sĩ", "chào bs",
               "thưa bác sĩ", "bác sĩ ơi", "cho em hỏi", "cho tôi hỏi", "cho mình hỏi", "xin hỏi",
               "em xin cảm ơn", "xin cảm ơn", "em cảm ơn", "cảm ơn bác sĩ", "cảm ơn",
               "mong bác sĩ tư vấn", "mong bác sĩ giúp", "mong được tư vấn", "nhờ bác sĩ tư vấn"]

# Từ xuất hiện ở mọi lớp nhưng không giúp phân biệt chuyên khoa
STOPWORDS = {
    "bác_sĩ", "bs", "ạ", "à", "ơi", "nhé", "nha", "thì", "là", "mà", "và", "của", "có", "được", "bị", "cho",
    "với", "này", "đó", "kia", "các", "những", "một", "cái", "rồi", "đã", "đang", "sẽ", "cũng", "nên",
    "em", "tôi", "mình", "con", "cháu", "anh", "chị", "bạn", "ai", "gì", "nào", "sao", "như", "vậy", "thế",
    "rất", "quá", "lắm", "hơn", "nhiều", "ít", "lại", "ra", "vào", "lên", "xuống", "khi", "nếu",
    "để", "do", "vì", "nhưng", "hay", "hoặc", "từ", "đến", "trong", "ngoài", "trên", "dưới", "về", "theo",
    "xin", "hỏi", "giúp", "tư_vấn", "cảm_ơn", "chào", "ngày", "tháng", "năm", "lần", "hiện", "nay",
    "không", "phải", "đi", "sau", "trước", "thấy", "cần", "muốn", "biết", "nữa", "vẫn", "chỉ", "luôn",
    "thường", "khoảng", "thời_gian", "hiện_tại", "hiện_nay", "ngày_nay", "thế_nào", "như_thế_nào",
    "bao_lâu", "bao_giờ", "alobacsi", "chào_alobacsi", "người", "thể", "làm",
    "có_thể", "như_vậy", "làm_sao", "cách", "lúc", "còn", "hết", "đây", "mới", "chưa", "cả", "gần",
    "mỗi", "nó", "giờ", "thêm", "đều", "nhà", "bình_thường", "tình_trạng", "email",
}


# Dấu hiệu của chữ ký người hỏi trong ngoặc cuối câu: tuổi, "Tên - Nơi ở", Zalo/Facebook, giấu tên...
DAU_HIEU_CHU_KY = r"tuổi|\s[-–]|[-–]\s|\bzl\b|zalo|\bfb\b|giấu tên|họ tên|\.\.\.|…"
# chữ cái viết hoa tiếng Việt (để nhận ra tên riêng)
CHU_HOA = "[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"


def an_danh(text):
    """Xóa thông tin cá nhân của người hỏi: chữ ký cuối câu, tên/email trong ngoặc, email, số điện thoại."""
    text = str(text)
    # cụm trong ngoặc ghi tên/email người hỏi: (Bạn đọc ...), (Tên - Email: ...), (... @gmail.com)
    text = re.sub(r"\([^()]*(@|email|bạn đọc)[^()]*\)?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[?email\s*protected\]?", " ", text, flags=re.IGNORECASE)   # email bị website che thành "[email protected]"
    text = re.sub(r"\S+@\S+", " ", text)                                         # email còn sót
    # chữ ký trong ngoặc ở cuối câu hỏi, ví dụ (Trần Thị B, 28 tuổi - Cần Thơ), (ZL C):
    # xóa nếu ngắn (≤ 5 từ) hoặc có dấu hiệu chữ ký (≤ 12 từ); câu dài trong ngoặc là nội dung nên giữ lại
    cuoi = re.search(r"\(([^()]{1,120})\)\s*\.?\s*$", text)
    if cuoi:
        so_tu = len(cuoi.group(1).split())
        if (so_tu <= 5 or re.search(r"fanpage|facebook", cuoi.group(1), flags=re.IGNORECASE)
                or (so_tu <= 12 and re.search(DAU_HIEU_CHU_KY, cuoi.group(1), flags=re.IGNORECASE))):
            text = text[:cuoi.start()]
    # chữ ký nằm giữa bài (bài gộp nhiều câu hỏi), ví dụ "(Vũ Văn A, 22 tuổi - Hà Nội)": bắt đầu bằng tên viết hoa
    text = re.sub(r"\((?:[A-ZÀ-ỸĐ][^\s(),]*\s?){1,4},\s*\d{1,3}\s*tuổi\s*[-–,][^()]{1,40}\)", " ", text)
    # tên bạn đọc do trang web gọi trong tiêu đề/lời nhắn, ví dụ "AloBacsi nhắn bạn Nguyễn Văn A ..." -> "nhắn bạn ..."
    ten = rf"{CHU_HOA}(?:\w|\.(?=\w))*"                     # một chữ của tên, cho phép viết tắt kiểu Đ.V.T
    text = re.sub(rf"\b([Bb]ạn)\s+{ten}(?:\s{ten}){{0,3}}", r"\1", text)
    text = re.sub(r"(\+84|0)\d[\d\s\.]{7,12}\d", " ", text)                      # số điện thoại
    return " ".join(text.split())


# Tên người hỏi tự xưng ("Em tên Bình") hoặc ký ngoài các dạng mà an_danh đã xử lý
CHU_TEN = rf"{CHU_HOA}[a-zà-ỹđ]+"                                  # một chữ của tên
TEN_NGAN = rf"{CHU_TEN}(?:\s{CHU_TEN}){{0,3}}"                      # 1-4 chữ
TEN_DAI = rf"{CHU_TEN}(?:\s{CHU_TEN}){{1,3}}"                       # 2-4 chữ
TU_XUNG = r"(?:[Ee]m|[Cc]háu|[Cc]on|[Tt]ôi|[Mm]ình)"
MAU_TEN = [
    rf"\b{TU_XUNG}(?:\s(?:ấy\s)?tên(?:\slà)?|\slà)\s({TEN_NGAN})(?![\w?])",   # "Em tên là Bình", "Tôi là Trần Thị B"
    rf"\b(?:BS|[Bb]ác sĩ)(?:\stư)?\stên\s({TEN_NGAN})",
    rf"^{TU_XUNG}\s({TEN_DAI})(?=\s[a-zà-ỹđ])",                     # "Cháu Trần B ở Cần Thơ..." ở đầu câu hỏi
    rf"[Bb]ạn đọc\s({TEN_DAI})\s*$",
    rf"[.!?]\s+({TEN_DAI})\s*(?:[-–]\s*(?:{TEN_DAI})?\s*\)?)?\s*$",   # ký cuối câu: "... cảm ơn. Trần Thị B - Cần Thơ"
    rf"\(({TEN_DAI})(?=\)\s*,?\s*$|\s[-–])",                      # "(Trần Thị B)," ở cuối hoặc "(Trần Thị B - Cần Thơ"
    rf"\(((?:{CHU_HOA}\.?){{1,3}}\s{CHU_TEN})(?=\s[-–])",         # "(T.T Bình - Cần Thơ)"
]


def che_ten(text):
    """Thay tên người hỏi trong câu bằng "[tên]". Trả về (câu đã che, danh sách tên đã che)."""
    goc, text = text, unicodedata.normalize("NFC", text)               # đưa chữ gõ dấu kiểu tổ hợp về dạng dựng sẵn
    ten = []

    def thay(m):
        ten.append(m.group(1))
        dau = m.start(1) - m.start()
        return m.group(0)[:dau] + "[tên]" + m.group(0)[dau + len(m.group(1)):]

    for mau in MAU_TEN:
        text = re.sub(mau, thay, text)
    for t in set(ten):                                                # tên nhắc lại ở câu sau: "bé Bình"
        text = re.sub(rf"\b([Bb]é|{TU_XUNG})\s{re.escape(t)}\b", r"\1 [tên]", text)
    return (text, ten) if ten else (goc, ten)                         # câu không có tên thì giữ nguyên


def tu_chua_ten(text_clean, ten):
    """Tìm các từ (đã tách) trong text_clean ứng với một tên, ví dụ "Trần Thị B" -> ["trần_thị_b"]."""
    can_tim = re.sub(r"[^\w\s]", " ", ten.lower()).split()
    am_tiet = [(a, tu) for tu in text_clean.split() for a in tu.split("_") if a]
    for i in range(len(am_tiet) - len(can_tim) + 1):
        if [a for a, _ in am_tiet[i:i + len(can_tim)]] == can_tim:
            return list(dict.fromkeys(tu for _, tu in am_tiet[i:i + len(can_tim)]))
    return []


def tien_xu_ly(text):
    """Câu hỏi gốc -> chuỗi các từ đã tách, viết thường, bỏ dấu câu, số và stopwords."""
    text = str(text)
    for cum in CUM_XA_GIAO:                                   # 1. bỏ cụm xã giao
        text = re.sub(re.escape(cum), " ", text, flags=re.IGNORECASE)
    text = word_tokenize(text, format="text")               # 2. tách từ (trước khi đổi chữ thường)
    text = text.lower()                                     # 3. chữ thường
    text = re.sub(r"[^\w\s]", " ", text)                    #    bỏ dấu câu
    text = re.sub(r"\d+", " ", text)                        #    bỏ số
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 1)   # 4. bỏ stopwords
