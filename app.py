"""
Streamlit App cho Walmart Sales Forecasting
Giao diện tương tác để visualize dữ liệu và phân tích dự báo
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import pickle
from datetime import datetime, date
import warnings
warnings.filterwarnings('ignore')

# Thêm src vào path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, OUTPUT_REPORTS_DIR, MODELS_DIR
import xgboost as xgb
import ast

# Cấu hình trang
st.set_page_config(
    page_title="Walmart Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS tùy chỉnh
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load dữ liệu đã preprocess"""
    try:
        train_detail_path = os.path.join(DATA_PROCESSED_DIR, 'train_detail.csv')
        store_path = os.path.join(DATA_RAW_DIR, 'walmart-stores.csv')
        
        if not os.path.exists(train_detail_path):
            st.error(f"Không tìm thấy file: {train_detail_path}")
            st.info("Vui lòng chạy preprocessing.py trước")
            return None, None
        
        train_detail = pd.read_csv(train_detail_path)
        train_detail['Date'] = pd.to_datetime(train_detail['Date'])
        
        # Load store data để lấy Type labels
        store_df = None
        if os.path.exists(store_path):
            store_df = pd.read_csv(store_path)
        
        return train_detail, store_df
    except Exception as e:
        st.error(f"Lỗi khi load dữ liệu: {e}")
        return None, None

@st.cache_resource
def load_or_train_model():
    """Load hoặc train XGBoost Tuned model"""
    model_path = os.path.join(MODELS_DIR, 'xgboost_tuned_model.pkl')
    best_params_path = os.path.join(OUTPUT_REPORTS_DIR, 'tuned_models_best_params.csv')
    
    # Thử load model đã lưu
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                return model_data['model'], model_data['feature_names']
        except:
            pass
    
    # Nếu không có model đã lưu, train mới
    try:
        train_detail_path = os.path.join(DATA_PROCESSED_DIR, 'train_detail.csv')
        feature_chosen_path = os.path.join(DATA_PROCESSED_DIR, 'feature_chosen.csv')
        
        if not os.path.exists(train_detail_path) or not os.path.exists(best_params_path):
            return None, None
        
        # Load data
        train_detail = pd.read_csv(train_detail_path)
        train_detail['Date'] = pd.to_datetime(train_detail['Date'])
        
        # Load features
        if os.path.exists(feature_chosen_path):
            feature_chosen_df = pd.read_csv(feature_chosen_path)
            feature_names = feature_chosen_df['Feature'].tolist()
        else:
            feature_names = [col for col in train_detail.columns 
                           if col not in ['Date', 'Weekly_Sales']]
        
        # Prepare data
        available_features = [f for f in feature_names if f in train_detail.columns]
        X = train_detail[available_features].copy()
        y = train_detail['Weekly_Sales'].copy()
        X = X.fillna(0)
        
        # Load best parameters
        best_params_df = pd.read_csv(best_params_path)
        xgb_row = best_params_df[best_params_df['Model'] == 'XGBoost']
        
        if len(xgb_row) == 0:
            return None, None
        
        params_str = xgb_row.iloc[0]['Best_Params']
        params_dict = ast.literal_eval(params_str)
        
        # Tạo và train model
        params_dict['random_state'] = 42
        params_dict['verbosity'] = 0
        if 'n_jobs' in params_dict:
            del params_dict['n_jobs']
        
        model = xgb.XGBRegressor(**params_dict)
        model.fit(X, y)
        
        # Lưu model
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump({'model': model, 'feature_names': available_features}, f)
        
        return model, available_features
        
    except Exception as e:
        st.error(f"Lỗi khi train model: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None, None

def create_type_mapping(store_df, train_detail):
    """Tạo mapping từ Store ID sang Type (A/B/C)"""
    train_detail = train_detail.copy()
    
    # Ưu tiên: map từ Type numeric trong train_detail (A=3, B=2, C=1)
    if 'Type' in train_detail.columns:
        train_detail['Type_Label'] = train_detail['Type'].map({3: 'A', 2: 'B', 1: 'C'})
    # Fallback: dùng store_df nếu có
    elif store_df is not None and 'Type' in store_df.columns:
        type_map = dict(zip(store_df['Store'], store_df['Type']))
        train_detail['Type_Label'] = train_detail['Store'].map(type_map)
    else:
        train_detail['Type_Label'] = 'Unknown'
    
    return train_detail

def main():
    """Hàm chính của ứng dụng"""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Walmart Sales Forecasting Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Đang tải dữ liệu..."):
        train_detail, store_df = load_data()
    
    if train_detail is None:
        st.stop()
    
    # Load model
    with st.spinner("Đang tải mô hình..."):
        model, feature_names = load_or_train_model()
    
    if model is None or feature_names is None:
        st.warning("⚠️ Không thể load mô hình. Một số tính năng có thể không hoạt động.")
        st.info("Vui lòng chạy pipeline training trước (main.py)")
    
    # Tạo Type mapping
    train_detail = create_type_mapping(store_df, train_detail)
    
    # Sidebar - Filters
    st.sidebar.header("🔍 Bộ lọc dữ liệu")
    
    # Store filter
    stores = sorted(train_detail['Store'].unique())
    selected_stores = st.sidebar.multiselect(
        "Chọn mã Store (1-45)",
        stores,
        default=stores[:10] if len(stores) > 10 else stores
    )
    
    # Dept filter
    depts = sorted(train_detail['Dept'].unique())
    selected_depts = st.sidebar.multiselect(
        "Chọn mã Dept (1-99)",
        depts,
        default=depts[:10] if len(depts) > 10 else depts
    )
    
    # Date range filter
    min_date = train_detail['Date'].min().date()
    max_date = train_detail['Date'].max().date()
    
    date_range = st.sidebar.date_input(
        "Chọn khoảng thời gian",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Filter data
    filtered_data = train_detail.copy()
    
    if selected_stores:
        filtered_data = filtered_data[filtered_data['Store'].isin(selected_stores)]
    if selected_depts:
        filtered_data = filtered_data[filtered_data['Dept'].isin(selected_depts)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered_data = filtered_data[
            (filtered_data['Date'].dt.date >= start_date) & 
            (filtered_data['Date'].dt.date <= end_date)
        ]
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["📈 Trực quan hóa dữ liệu", "🔮 What-if Analysis", "🏪 Phân tích loại cửa hàng"])
    
    # TAB 1: Data Visualization
    with tab1:
        st.header("Trực quan hóa dữ liệu")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Tổng số bản ghi", f"{len(filtered_data):,}")
        with col2:
            st.metric("Số cửa hàng", filtered_data['Store'].nunique())
        with col3:
            st.metric("Số phòng ban", filtered_data['Dept'].nunique())
        with col4:
            avg_sales = filtered_data['Weekly_Sales'].mean()
            st.metric("Doanh số TB", f"${avg_sales:,.2f}")
        
        # Heatmap options
        st.subheader("Bản đồ nhiệt (Heatmap)")
        
        col1, col2 = st.columns(2)
        with col1:
            aggregation_method = st.selectbox(
                "Phương pháp tổng hợp",
                ["Trung bình", "Tổng", "Tối đa", "Tối thiểu"]
            )
        
        with col2:
            show_values = st.checkbox("Hiển thị giá trị trên heatmap", value=False)
        
        # Tạo heatmap data
        if len(filtered_data) > 0:
            if aggregation_method == "Trung bình":
                heatmap_data = filtered_data.groupby(['Store', 'Dept'])['Weekly_Sales'].mean().reset_index()
            elif aggregation_method == "Tổng":
                heatmap_data = filtered_data.groupby(['Store', 'Dept'])['Weekly_Sales'].sum().reset_index()
            elif aggregation_method == "Tối đa":
                heatmap_data = filtered_data.groupby(['Store', 'Dept'])['Weekly_Sales'].max().reset_index()
            else:
                heatmap_data = filtered_data.groupby(['Store', 'Dept'])['Weekly_Sales'].min().reset_index()
            
            # Pivot để tạo heatmap matrix
            heatmap_pivot = heatmap_data.pivot(index='Store', columns='Dept', values='Weekly_Sales')
            
            # Vẽ heatmap
            fig, ax = plt.subplots(figsize=(16, 10))
            sns.heatmap(
                heatmap_pivot,
                cmap='YlOrRd',
                annot=show_values,
                fmt='.0f',
                cbar_kws={'label': 'Doanh số ($)'},
                ax=ax
            )
            ax.set_xlabel('Phòng ban (Dept)', fontsize=12)
            ax.set_ylabel('Cửa hàng (Store)', fontsize=12)
            ax.set_title(f'Heatmap: Doanh số - {aggregation_method}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Thống kê
            st.subheader("Thống kê")
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Top 10 Store-Dept có doanh số cao nhất:**")
                top_sales = heatmap_data.nlargest(10, 'Weekly_Sales')
                st.dataframe(top_sales[['Store', 'Dept', 'Weekly_Sales']].style.format({'Weekly_Sales': '${:,.2f}'}))
            
            with col2:
                st.write("**Top 10 Store-Dept có doanh số thấp nhất:**")
                bottom_sales = heatmap_data.nsmallest(10, 'Weekly_Sales')
                st.dataframe(bottom_sales[['Store', 'Dept', 'Weekly_Sales']].style.format({'Weekly_Sales': '${:,.2f}'}))
        else:
            st.warning("Không có dữ liệu sau khi lọc. Vui lòng điều chỉnh bộ lọc.")
    
    # TAB 2: What-if Analysis
    with tab2:
        st.header("🔮 What-if Analysis")
        st.markdown("Nhập các thông số để dự báo doanh số sử dụng mô hình XGBoost Tuned")
        
        if model is None or feature_names is None:
            st.error("❌ Không thể thực hiện dự báo. Mô hình chưa được train.")
            st.info("Vui lòng chạy pipeline training (main.py) để train mô hình trước.")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Input Form")
                store_input = st.number_input("Mã cửa hàng (Store)", min_value=1, max_value=45, value=1)
                dept_input = st.number_input("Mã phòng ban (Dept)", min_value=1, max_value=99, value=1)
                date_input = st.date_input("Ngày", value=date.today())
                is_holiday = st.checkbox("IsHoliday", value=False)
            
            with col2:
                st.subheader("Thông tin bổ sung")
                # Lấy thông tin từ dữ liệu nếu có
                store_info = train_detail[train_detail['Store'] == store_input]
                if len(store_info) > 0:
                    if 'Size' in store_info.columns:
                        size_value = store_info['Size'].iloc[0]
                        st.info(f"**Size:** {size_value:,.0f} sq ft")
                    if 'Type_Label' in store_info.columns:
                        type_value = store_info['Type_Label'].iloc[0]
                        st.info(f"**Type:** {type_value}")
                
                # Tính toán Year, Week, Month từ date
                date_obj = pd.to_datetime(date_input)
                year_value = date_obj.year
                month_value = date_obj.month
                week_value = date_obj.isocalendar().week
                
                st.info(f"**Year:** {year_value}")
                st.info(f"**Month:** {month_value}")
                st.info(f"**Week:** {week_value}")
            
            # Predict button
            if st.button("🔮 Dự báo doanh số", type="primary"):
                try:
                    # Tạo input features
                    input_features = {}
                    
                    # Đảm bảo tất cả features có trong feature_names
                    for feat in feature_names:
                        if feat == 'Store':
                            input_features[feat] = store_input
                        elif feat == 'Dept':
                            input_features[feat] = dept_input
                        elif feat == 'IsHoliday':
                            input_features[feat] = 1 if is_holiday else 0
                        elif feat == 'Year':
                            input_features[feat] = year_value
                        elif feat == 'Month':
                            input_features[feat] = month_value
                        elif feat == 'Week':
                            input_features[feat] = week_value
                        elif feat == 'Size':
                            # Lấy từ dữ liệu nếu có
                            if len(store_info) > 0 and 'Size' in store_info.columns:
                                input_features[feat] = store_info['Size'].iloc[0]
                            else:
                                input_features[feat] = train_detail['Size'].mean() if 'Size' in train_detail.columns else 0
                        elif feat == 'Type':
                            # Lấy từ dữ liệu nếu có
                            if len(store_info) > 0 and 'Type' in store_info.columns:
                                input_features[feat] = store_info['Type'].iloc[0]
                            else:
                                input_features[feat] = train_detail['Type'].mean() if 'Type' in train_detail.columns else 2
                        else:
                            # Default value
                            if feat in train_detail.columns:
                                input_features[feat] = train_detail[feat].mean() if pd.api.types.is_numeric_dtype(train_detail[feat]) else 0
                            else:
                                input_features[feat] = 0
                    
                    # Tạo DataFrame với đúng thứ tự features
                    input_df = pd.DataFrame([input_features])[feature_names]
                    input_df = input_df.fillna(0)
                    
                    # Predict
                    prediction = model.predict(input_df)[0]
                    prediction = max(0, prediction)  # Đảm bảo không âm
                    
                    # Hiển thị kết quả
                    st.success("✅ Dự báo thành công!")
                    st.metric("Doanh số dự báo (Weekly_Sales)", f"${prediction:,.2f}")
                    
                    # So sánh với dữ liệu thực tế nếu có
                    actual_data = train_detail[
                        (train_detail['Store'] == store_input) & 
                        (train_detail['Dept'] == dept_input)
                    ]
                    
                    if len(actual_data) > 0:
                        actual_avg = actual_data['Weekly_Sales'].mean()
                        diff = prediction - actual_avg
                        diff_pct = (diff / actual_avg * 100) if actual_avg > 0 else 0
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Doanh số trung bình thực tế", f"${actual_avg:,.2f}")
                        with col2:
                            st.metric("Chênh lệch", f"${diff:,.2f}", f"{diff_pct:.1f}%")
                        
                        # Biểu đồ so sánh
                        fig, ax = plt.subplots(figsize=(8, 5))
                        categories = ['Dự báo', 'Thực tế (TB)']
                        values = [prediction, actual_avg]
                        colors = ['#1f77b4', '#ff7f0e']
                        bars = ax.bar(categories, values, color=colors, alpha=0.7)
                        ax.set_ylabel('Doanh số ($)', fontsize=12)
                        ax.set_title('So sánh dự báo với thực tế', fontsize=14, fontweight='bold')
                        ax.grid(True, alpha=0.3, axis='y')
                        
                        # Thêm giá trị trên cột
                        for bar, val in zip(bars, values):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'${val:,.0f}',
                                   ha='center', va='bottom', fontsize=11)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                
                except Exception as e:
                    st.error(f"Lỗi khi dự báo: {e}")
                    import traceback
                    st.error(traceback.format_exc())
    
    # TAB 3: Store Type Analysis
    with tab3:
        st.header("🏪 Phân tích loại cửa hàng")
        
        if 'Type_Label' not in filtered_data.columns:
            st.warning("Không có thông tin Type trong dữ liệu.")
        else:
            # Tính toán doanh số theo loại cửa hàng
            type_analysis = filtered_data.groupby('Type_Label')['Weekly_Sales'].agg([
                'mean', 'sum', 'count', 'std'
            ]).reset_index()
            type_analysis.columns = ['Type', 'Trung bình', 'Tổng', 'Số lượng', 'Độ lệch chuẩn']
            
            # Biểu đồ cột
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(type_analysis['Type'], type_analysis['Trung bình'], 
                         color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
            ax.set_xlabel('Loại cửa hàng', fontsize=12)
            ax.set_ylabel('Doanh số trung bình ($)', fontsize=12)
            ax.set_title('So sánh doanh số giữa các loại cửa hàng', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Thêm giá trị trên cột
            for bar, val in zip(bars, type_analysis['Trung bình']):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'${val:,.0f}',
                       ha='center', va='bottom', fontsize=11)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Bảng thống kê
            st.subheader("Thống kê chi tiết")
            st.dataframe(
                type_analysis.style.format({
                    'Trung bình': '${:,.2f}',
                    'Tổng': '${:,.2f}',
                    'Số lượng': '{:,.0f}',
                    'Độ lệch chuẩn': '${:,.2f}'
                })
            )
            
            # Phân tích thêm
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Phân bố doanh số")
                fig, ax = plt.subplots(figsize=(8, 5))
                for store_type in sorted(filtered_data['Type_Label'].unique()):
                    type_data = filtered_data[filtered_data['Type_Label'] == store_type]['Weekly_Sales']
                    ax.hist(type_data, bins=30, alpha=0.5, label=f'Type {store_type}')
                ax.set_xlabel('Doanh số ($)', fontsize=12)
                ax.set_ylabel('Tần suất', fontsize=12)
                ax.set_title('Phân bố doanh số theo loại cửa hàng', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.subheader("Box plot")
                fig, ax = plt.subplots(figsize=(8, 5))
                type_data_list = [filtered_data[filtered_data['Type_Label'] == t]['Weekly_Sales'].values 
                                 for t in sorted(filtered_data['Type_Label'].unique())]
                ax.boxplot(type_data_list, labels=sorted(filtered_data['Type_Label'].unique()))
                ax.set_xlabel('Loại cửa hàng', fontsize=12)
                ax.set_ylabel('Doanh số ($)', fontsize=12)
                ax.set_title('Phân bố doanh số (Box Plot)', fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            # Kết luận
            best_type = type_analysis.loc[type_analysis['Trung bình'].idxmax(), 'Type']
            st.success(f"✅ **Kết luận:** Loại cửa hàng {best_type} có doanh số trung bình cao nhất với ${type_analysis.loc[type_analysis['Trung bình'].idxmax(), 'Trung bình']:,.2f}")

if __name__ == "__main__":
    main()

