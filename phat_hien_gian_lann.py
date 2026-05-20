import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

# 1. CẤU HÌNH TRANG WEB
st.set_page_config(page_title="Hệ thống Phát hiện Gian lận", layout="wide")
st.title("📊 Ứng dụng Phân tích & Phát hiện Gian lận Tài chính")
st.write("---")

# 2. THANH BÊN (SIDEBAR) - BÀI TẬP PYTHON CƠ BẢN
st.sidebar.header("🛠️ Bài tập Python cơ bản")

def tinh_giai_thua(n):
    if n == 0 or n == 1:
        return 1
    giai_thua = 1
    for i in range(2, n + 1):
        giai_thua *= i
    return giai_thua

st.sidebar.subheader("1. Tính giai thừa")
number = st.sidebar.number_input("Nhập số nguyên n:", min_value=0, max_value=20, value=5, step=1)
if st.sidebar.button("Tính kết quả"):
    st.sidebar.success(f"Giai thừa của {number} là: {tinh_giai_thua(number)}")

# 3. TRANG CHÍNH - XỬ LÝ SỐ LIỆU GIAN LẬN BCTC
try:
    # Đọc dữ liệu từ file CSV nằm cùng thư mục Downloads
    df = pd.read_csv("Financial Statement Anomaly Dataset.csv")
    
    st.header("1. Tổng quan bộ dữ liệu tài chính")
    st.write(f"Bộ dữ liệu hiện có **{df.shape[0]}** dòng và **{df.shape[1]}** cột chỉ số tài chính.")
    st.dataframe(df.head(), use_container_width=True)
    
    st.header("2. Cấu hình mô hình AI (Isolation Forest)")
    contamination = st.slider("Chọn tỷ lệ dữ liệu bất thường dự kiến (% Anomaly):", 
                              min_value=1.0, max_value=15.0, value=5.0, step=0.5)
    contamination_rate = contamination / 100.0

    if st.button("🚀 Chạy mô hình phát hiện gian lận"):
        with st.spinner("Hệ thống đang phân tích dữ liệu số..."):
            
            # CHỖ NÀY ĐÃ ĐƯỢC FIX: Chỉ lấy các cột số gốc, loại bỏ các cột chữ nếu có để tránh lỗi ValueError
            cac_cot_so = df.select_dtypes(include=['number']).copy()
            if 'Kết quả' in cac_cot_so.columns:
                cac_cot_so = cac_cot_so.drop(columns=['Kết quả'])
            
            # Thuật toán cô lập các điểm số liệu bất thường
            model = IsolationForest(contamination=contamination_rate, random_state=42)
            model.fit(cac_cot_so)
            
            df['Kết quả'] = model.predict(cac_cot_so)
            df['Trạng thái'] = df['Kết quả'].map({1: "Bình thường", -1: "🚨 Nghi ngờ gian lận"})
            
            danh_sach_gian_lan = df[df['Kết quả'] == -1].drop(columns=['Kết quả'])
            st.success("Phân tích hoàn tất!")
            
            st.header("3. Kết quả phát hiện điểm bất thường")
            col1, col2 = st.columns(2)
            col1.metric("Tổng số báo cáo được quét", len(df))
            col2.metric("Số lượng nghi ngờ gian lận", len(danh_sach_gian_lan))
            st.subheader("Danh sách chi tiết các báo cáo tài chính có số liệu bất thường:")
            if not danh_sach_gian_lan.empty:
                st.dataframe(danh_sach_gian_lan, use_container_width=True)
                
                csv_data = danh_sach_gian_lan.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Tải xuống danh sách gian lận (.CSV)",
                    data=csv_data,
                    file_name="Bao_cao_gian_lan_tai_chinh.csv",
                    mime="text/csv"
                )
            else:
                st.info("Không tìm thấy điểm bất thường nào với cấu hình hiện tại.")

except FileNotFoundError:
    st.error("❌ Không tìm thấy file 'Financial Statement Anomaly Dataset.csv'. Bạn hãy chắc chắn file CSV này đã được để cùng trong thư mục với file code của bạn.")