# =================================================================================
#           交互式数据驱动产能预测平台 v1.5 
# =================================================================================
import streamlit as st
import pandas as pd
import numpy as np
import copy # 新增：用于深度拷贝数据对象
from scipy import stats # 新增：用于Box-Cox变换
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error # 确保 mean_squared_error 存在
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import xgboost as xgb
import lightgbm as lgb
import optuna
import shap
import seaborn as sns
import matplotlib.pyplot as plt
import io

# --- 1. 页面基础设置 ---
st.set_page_config(page_title="交互式产能预测平台", page_icon="🌊", layout="wide")

# --- 2. 初始化会话状态 (Session State) ---
# ★★★★★★★★★★★★★★★★★ 核心修改1：更稳健的状态初始化 ★★★★★★★★★★★★★★★★★
# 定义一个包含所有状态默认值的字典
# (位于代码顶部)
SESSION_DEFAULTS = {
    'raw_df': None, 'processed_df': None, 'target_variable': None,
    'feature_variables': [], 'identifier_columns': [], 'trained_models': {},
    'model_scores': {}, 'optimized_model': None, 'model_artifacts': {},
    'file_name': None,
    # ★★★★★★★★★★★★★★★★★ 新增的状态变量 ★★★★★★★★★★★★★★★★★
    'temp_df': None, # 用于存储清洗过程中的临时数据副本
    'cleaned_indices': {'outliers': {}, 'imputed': {}} # 记录被修改单元格的索引，用于高亮显示
}
# 循环检查，如果某个键不存在，就用默认值创建它
for key, value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

# --- 3. 侧边栏 (Sidebar) - 全局控制面板 ---
with st.sidebar:
    st.title("⚙️ 控制面板")
    st.header("1. 数据导入")
    uploaded_file = st.file_uploader("请上传您的Excel或CSV数据文件", type=['csv', 'xlsx'])

# 首先，必须确保文件已上传 (uploaded_file 不是 None)
    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.file_name:
            try:
                st.toast("检测到新文件，正在加载...")
                df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                
                # ★★★★★★★★★★★★★★★★★ 核心修改：在加载后立即进行类型转换 ★★★★★★★★★★★★★★★★★
                id_keywords = ['号', 'id', '编号', '名称', 'name', '井']
                guessed_ids = [col for col in df.columns if any(keyword in col.lower() for keyword in id_keywords)]
                for col in guessed_ids:
                    if col in df.columns:
                        df[col] = df[col].astype(str)
                # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                
                for key, value in SESSION_DEFAULTS.items(): st.session_state[key] = value
                st.session_state.raw_df = df
                st.session_state.processed_df = df.copy()
                st.session_state.file_name = uploaded_file.name
                st.success("数据文件加载/更新成功！")
                st.rerun()
            except Exception as e:
                st.error(f"文件读取失败: {e}")
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

    if st.session_state.get('raw_df') is not None:
        st.header("2. 定义变量")
        df_columns = st.session_state['raw_df'].columns.tolist()
        
        current_target = st.session_state.get('target_variable')
        if current_target not in df_columns: current_target = None
        target_index = df_columns.index(current_target) if current_target else 0
        st.session_state['target_variable'] = st.selectbox(
            "请选择目标变量:", options=df_columns, index=target_index
        )
        
        candidate_cols = [col for col in df_columns if col != st.session_state['target_variable']]
        
        def guess_identifier_cols(df, target):
            id_keywords = ['号', 'id', '编号', '名称', 'name', '井']
            # ★★★ 核心修改1：确保猜测结果不包含目标变量 ★★★
            guessed_cols = [
                col for col in df.columns 
                if any(keyword in col.lower() for keyword in id_keywords) and col != target
            ]
            return guessed_cols

        st.session_state['identifier_columns'] = st.multiselect(
            "请确认标识符列 (将被自动排除):",
            options=candidate_cols,
            default=guess_identifier_cols(st.session_state['raw_df'], st.session_state['target_variable'])
        )
        available_features = [col for col in candidate_cols if col not in st.session_state['identifier_columns']]
        
        default_features = st.session_state.get('feature_variables', [])
        if not default_features: default_features = available_features
        default_features = [f for f in default_features if f in available_features]
        
        st.session_state['feature_variables'] = st.multiselect(
            "请选择用于建模的特征变量:",
            options=available_features,
            default=default_features
        )
        st.info(f"已选择 **{len(st.session_state['feature_variables'])}** 个特征和 **1** 个目标变量。")
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

# --- 4. 主页面 - 各功能模块 ---
st.title("🌊 页岩油智算引擎")
if st.session_state['raw_df'] is None:
    st.info("👋 欢迎使用本平台！请在左侧侧边栏上传您的数据文件以开始分析。")
else:
    # --- 创建选项卡 ---
    tabs = st.tabs([
        "① 数据概览与清洗", "② 单变量分析", "③ 多变量分析", "④ 特征交互", 
        "⑤ 特征工程", "⑥ 模型训练与优化", "⑦ 模型评估", 
        "⑧ 部分依赖图 (PDP) 分析中心", "⑨ 模型应用"
    ])
    
# --- Tab 1: 数据概览与清洗 ---
    with tabs[0]:
        st.header("数据概览与交互式清洗")
        
        # 初始化或同步临时数据副本
        if 'temp_df' not in st.session_state or st.session_state.temp_df is None:
            st.session_state.temp_df = st.session_state.processed_df.copy()
        if 'cleaned_indices' not in st.session_state:
            st.session_state.cleaned_indices = {'outliers': {}, 'imputed': {}}

        # --- 可视化高亮函数 (用于表格) ---
        def highlight_cells(data):
            df = data.copy().astype(str)
            styles = pd.DataFrame('', index=df.index, columns=df.columns)
            # 用一种颜色统一高亮所有被替换为空值的单元格
            for col, indices in st.session_state.cleaned_indices.get('outliers', {}).items():
                styles.loc[indices, col] = 'background-color: #FFCDD2; color: #D32F2F; font-weight: bold;'
            for col, indices in st.session_state.cleaned_indices.get('imputed', {}).items():
                styles.loc[indices, col] = 'background-color: #C8E6C9; color: #2E7D32; font-weight: bold;'
            return styles

        # --- 布局 ---
        col1, col2 = st.columns([1, 1.5]) # 左侧控制面板，右侧数据预览

        # --- 右侧：数据预览区 ---
        with col2:
            st.subheader("数据清洗效果预览")
            st.markdown("红色背景表示**异常值** (已替换为空)，绿色背景表示**新填充**的值。")
            st.dataframe(st.session_state.temp_df.style.apply(highlight_cells, axis=None), height=600)

        # --- 左侧：清洗流程控制 ---
        with col1:
            st.subheader("数据清洗工具箱")
            
            # --- 工具一: 缺失值填充 ---
            with st.expander("工具一：缺失值填充 (Imputation)"):
                cols_with_na_impute = st.session_state.temp_df.columns[st.session_state.temp_df.isna().any()].tolist()
                if not cols_with_na_impute:
                    st.info("当前数据没有需要填充的缺失值。")
                else:
                    impute_col = st.selectbox("选择一个特征进行缺失值填充与可视化:", options=cols_with_na_impute)
                    impute_method = st.selectbox("选择填充方法:", options=["中位数 (Median)", "均值 (Mean)", "众数 (Mode)"])
                    
                    if st.button("执行插值"):
                        temp_df_copy = st.session_state.temp_df.copy()
                        if impute_col in temp_df_copy.columns and temp_df_copy[impute_col].isna().any():
                            before_imputation = temp_df_copy[impute_col].dropna()
                            imputed_indices = temp_df_copy[temp_df_copy[impute_col].isna()].index
                            
                            fill_value = 0
                            if impute_method == "中位数 (Median)": fill_value = temp_df_copy[impute_col].median()
                            elif impute_method == "均值 (Mean)": fill_value = temp_df_copy[impute_col].mean()
                            elif impute_method == "众数 (Mode)": fill_value = temp_df_copy[impute_col].mode()[0]
                            
                            temp_df_copy[impute_col].fillna(fill_value, inplace=True)
                            st.session_state.cleaned_indices['imputed'][impute_col] = imputed_indices
                            st.session_state.temp_df = temp_df_copy
                            
                            fig = go.Figure()
                            fig.add_trace(go.Histogram(x=before_imputation, name='填充前分布', marker_color='#1f77b4', opacity=0.75))
                            fig.add_trace(go.Histogram(x=temp_df_copy[impute_col], name='填充后分布', marker_color='#ff7f0e', opacity=0.6))
                            fig.add_vline(x=fill_value, line_dash="dash", line_color="green", annotation_text=f"填充值: {fill_value:.2f}")
                            fig.update_layout(barmode='overlay', title_text=f"特征 '{impute_col}' 的插值效果对比")
                            st.plotly_chart(fig, use_container_width=True)
                            st.success(f"已在 '{impute_col}' 列中填充了 {len(imputed_indices)} 个缺失值。")
                            #st.rerun()

            # --- 工具二: 单变量异常值处理 (IQR) ---
            with st.expander("工具二：单变量异常值处理 (IQR方法)"):
                numeric_cols_outlier_iqr = st.session_state.temp_df.select_dtypes(include=np.number).columns.tolist()
                if not numeric_cols_outlier_iqr:
                    st.info("当前数据没有可供分析的数值型特征。")
                else:
                    outlier_col_iqr = st.selectbox("选择一个特征进行诊断:", options=numeric_cols_outlier_iqr, key="iqr_select")
                    iqr_multiplier = st.slider("IQR敏感度倍数:", 1.0, 5.0, 1.5, 0.1)
                    if st.button("诊断并处理单变量异常值"):
                        temp_df_copy = st.session_state.temp_df.copy()
                        Q1 = temp_df_copy[outlier_col_iqr].quantile(0.25); Q3 = temp_df_copy[outlier_col_iqr].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - iqr_multiplier * IQR; upper_bound = Q3 + iqr_multiplier * IQR
                        outlier_mask = (temp_df_copy[outlier_col_iqr] < lower_bound) | (temp_df_copy[outlier_col_iqr] > upper_bound)
                        outlier_indices = temp_df_copy[outlier_mask].index
                        
                        plot_df = pd.DataFrame({'Index': temp_df_copy.index, 'Value': temp_df_copy[outlier_col_iqr], 'Status': np.where(outlier_mask, '异常值', '正常值')})
                        fig = px.scatter(plot_df, x='Index', y='Value', color='Status', color_discrete_map={'正常值': 'dodgerblue', '异常值': 'crimson'}, title=f"'{outlier_col_iqr}' 的异常值诊断")
                        fig.add_hline(y=upper_bound, line_dash="dash", line_color="red", annotation_text=f"上限: {upper_bound:.2f}")
                        fig.add_hline(y=lower_bound, line_dash="dash", line_color="red", annotation_text=f"下限: {lower_bound:.2f}")
                        st.plotly_chart(fig, use_container_width=True)

                        if not outlier_indices.empty:
                            st.session_state.cleaned_indices['outliers'][outlier_col_iqr] = outlier_indices
                            temp_df_copy.loc[outlier_indices, outlier_col_iqr] = np.nan
                            st.session_state.temp_df = temp_df_copy
                            st.success(f"已将 '{outlier_col_iqr}' 列中的 {len(outlier_indices)} 个异常值替换为空值。")
                            #st.rerun()
                        else:
                            st.info("未发现异常值。")

            # --- 工具三: 关系异常值处理 (回归法) ---
            with st.expander("工具三：关系异常值处理 (回归法)"):
                target_reg = st.session_state.target_variable
                features_reg = [f for f in st.session_state.feature_variables if f in st.session_state.temp_df.select_dtypes(include=np.number).columns]
                if not features_reg or not target_reg:
                    st.info("请先在侧边栏选择特征和目标变量。")
                else:
                    feature_reg = st.selectbox("选择特征变量 (X轴):", options=features_reg)
                    st.text_input("目标变量 (Y轴):", value=target_reg, disabled=True)
                    residual_std_multiplier = st.slider("残差标准差倍数:", 1.0, 4.0, 2.0, 0.1, help="数值越小，判断越严格，剔除的点越多。")
                    
                    if st.button("诊断并处理关系异常值"):
                        temp_df_copy = st.session_state.temp_df.copy()
                        subset_df = temp_df_copy[[feature_reg, target_reg]].dropna()
                        
                        X_reg = subset_df[[feature_reg]]
                        y_reg = subset_df[target_reg]
                        
                        model_reg = LinearRegression().fit(X_reg, y_reg)
                        predictions = model_reg.predict(X_reg)
                        residuals = y_reg - predictions
                        residual_std = residuals.std()
                        
                        outlier_threshold = residual_std_multiplier * residual_std
                        outlier_mask_reg = np.abs(residuals) > outlier_threshold
                        outlier_indices_reg = subset_df[outlier_mask_reg].index

                        plot_df_reg = subset_df.copy()
                        plot_df_reg['Status'] = np.where(outlier_mask_reg, '异常值', '正常值')
                        
                        fig = px.scatter(plot_df_reg, x=feature_reg, y=target_reg, color='Status', color_discrete_map={'正常值': 'dodgerblue', '异常值': 'crimson'}, title=f"'{feature_reg}' 与 '{target_reg}' 的关系异常值诊断")
                        
                        x_range = np.linspace(X_reg.min(), X_reg.max(), 100).reshape(-1, 1)
                        y_range_pred = model_reg.predict(x_range)
                        fig.add_trace(go.Scatter(x=x_range.flatten(), y=y_range_pred, mode='lines', name='回归线', line=dict(color='black')))
                        fig.add_trace(go.Scatter(x=x_range.flatten(), y=y_range_pred + outlier_threshold, mode='lines', name='剔除上边界', line=dict(color='red', dash='dash')))
                        fig.add_trace(go.Scatter(x=x_range.flatten(), y=y_range_pred - outlier_threshold, mode='lines', name='剔除下边界', line=dict(color='red', dash='dash')))
                        st.plotly_chart(fig, use_container_width=True)

                        if not outlier_indices_reg.empty:
                            st.session_state.cleaned_indices['outliers'][feature_reg] = outlier_indices_reg
                            temp_df_copy.loc[outlier_indices_reg, feature_reg] = np.nan
                            st.session_state.temp_df = temp_df_copy
                            st.success(f"已将 '{feature_reg}' 列中的 {len(outlier_indices_reg)} 个关系异常值替换为空值。")
                            #st.rerun()
                        else:
                            st.info("未发现关系异常值。")
            
            # --- 步骤4: 确认与重置 ---
            st.subheader("最终确认")
            st.markdown("---")
            if st.button("✅ 应用所有更改到平台", type="primary"):
                st.session_state.processed_df = st.session_state.temp_df.copy()
                st.session_state.cleaned_indices = {'outliers': {}, 'imputed': {}}
                st.success("清洗后的数据已在整个平台生效！")
                st.rerun()
            
            if st.button("🔄 撤销本次所有清洗操作"):
                st.session_state.temp_df = st.session_state.processed_df.copy()
                st.session_state.cleaned_indices = {'outliers': {}, 'imputed': {}}
                st.info("所有未应用的更改已撤销。")
                st.rerun()

# --- Tab 2: 单变量分析与特征变换 ---
    with tabs[1]:
        st.header("单变量分析与特征变换")
        st.markdown("您可以在此查看单个特征的数据分布，并应用多种变换方法来优化其分布形态，以提升模型性能。")
        
        df_display = st.session_state.get('temp_df')

        if df_display is None:
            st.warning("请先在“数据概览与清洗”选项卡中加载数据。")
        else:
            numeric_cols = df_display.select_dtypes(include=np.number).columns.tolist()
            if not numeric_cols:
                st.info("当前数据没有可供分析的数值型特征。")
            else:
                # --- 特征选择 ---
                feature_to_analyze = st.selectbox(
                    "请选择要分析或变换的特征：", 
                    options=numeric_cols
                )

                if feature_to_analyze:
                    st.divider()
                    
                    # --- 可视化布局 ---
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("变换前 (Before)")
                        original_data = st.session_state.processed_df[feature_to_analyze].dropna()
                        fig_before = px.histogram(original_data, x=feature_to_analyze, title=f"'{feature_to_analyze}' 的原始分布")
                        st.plotly_chart(fig_before, use_container_width=True)

                    with col2:
                        st.subheader("变换后 (After)")
                        transformed_data = df_display[feature_to_analyze].dropna()
                        fig_after = px.histogram(transformed_data, x=feature_to_analyze, title=f"'{feature_to_analyze}' 的当前分布")
                        st.plotly_chart(fig_after, use_container_width=True)

                    st.divider()
                    
                    # --- 特征变换工具箱 ---
                    st.subheader("特征变换工具箱")
                    
                    # ★★★★★★★★★★★★★★★★★ 核心修改：从按钮升级为下拉菜单 ★★★★★★★★★★★★★★★★★
                    transform_method = st.selectbox(
                        "请选择一种变换方法:",
                        options=[
                            "无",
                            "对数变换 (Log Transform) - (处理右偏)",
                            "平方根变换 (Square Root) - (处理右偏)",
                            "反射+对数变换 (Reflect+Log) - (处理左偏)",
                            "平方变换 (Square Transform) - (处理左偏)",
                            "(推荐) Box-Cox变换 - (通用，要求数据>0)"
                        ]
                    )

                    if st.button(f"对 '{feature_to_analyze}' 应用变换", key=f"apply_{feature_to_analyze}"):
                        temp_df_copy = st.session_state.temp_df.copy()
                        selected_col = temp_df_copy[feature_to_analyze]
                        
                        try:
                            if transform_method == "对数变换 (Log Transform) - (处理右偏)":
                                if (selected_col <= 0).any():
                                    raise ValueError("列中包含非正数值，无法进行对数变换。")
                                temp_df_copy[feature_to_analyze] = np.log1p(selected_col)
                                st.success(f"已应用 '对数变换'。")

                            elif transform_method == "平方根变换 (Square Root) - (处理右偏)":
                                if (selected_col < 0).any():
                                    raise ValueError("列中包含负数值，无法进行平方根变换。")
                                temp_df_copy[feature_to_analyze] = np.sqrt(selected_col)
                                st.success(f"已应用 '平方根变换'。")
                            
                            elif transform_method == "反射+对数变换 (Reflect+Log) - (处理左偏)":
                                C = selected_col.max() + 1
                                reflected_col = C - selected_col
                                temp_df_copy[feature_to_analyze] = np.log1p(reflected_col)
                                st.success(f"已应用 '反射+对数变换'。")

                            elif transform_method == "平方变换 (Square Transform) - (处理左偏)":
                                temp_df_copy[feature_to_analyze] = selected_col ** 2
                                st.success(f"已应用 '平方变换'。")

                            elif transform_method == "(推荐) Box-Cox变换 - (通用，要求数据>0)":
                                if (selected_col <= 0).any():
                                    raise ValueError("列中包含非正数值，无法进行Box-Cox变换。")
                                transformed_data, _ = stats.boxcox(selected_col)
                                temp_df_copy[feature_to_analyze] = transformed_data
                                st.success(f"已应用 'Box-Cox变换'。")
                            
                            st.session_state.temp_df = temp_df_copy
                            st.rerun()

                        except ValueError as e:
                            st.error(f"变换失败: {e}")

                    # --- 撤销与应用 ---
                    st.markdown("---")
                    st.markdown("##### 操作确认")
                    b_col1, b_col2, _ = st.columns([1, 1, 2])
                    with b_col1:
                        if st.button("✅ 应用当前所有变换", type="primary", use_container_width=True):
                            st.session_state.processed_df = st.session_state.temp_df.copy()
                            st.session_state.cleaned_indices = {'outliers': {}, 'imputed': {}}
                            st.success("特征变换已在整个平台生效！")
                    with b_col2:
                        if st.button("🔄 撤销本次所有变换", use_container_width=True):
                            st.session_state.temp_df = st.session_state.processed_df.copy()
                            st.info("所有未应用的变换已撤销。")
                            st.rerun()

    # --- Tab 3: 多变量共线性分析 ---
    with tabs[2]: # 多变量共线性分析选项卡
        st.header("多变量共线性分析")
        if not st.session_state.get('feature_variables'):
            st.warning("请在侧边栏“定义变量”部分至少选择一个特征。")
        else:
            df_features = st.session_state['processed_df'][st.session_state['feature_variables']]
            numeric_df = df_features.select_dtypes(include=np.number)
            if numeric_df.shape[1] < 2:
                st.warning("请至少选择两个数值类型的特征来进行多变量分析。")
            else:
                # ★★★ 核心修改2：将方法名改为全小写 ★★★
                corr_methods = ["pearson", "spearman", "kendall"]
                
                cols = st.columns(len(corr_methods))
                for i, method in enumerate(corr_methods):
                    with cols[i]:
                        st.subheader(f"{method.capitalize()} 相关性")
                        corr_matrix = numeric_df.corr(method=method)
                        fig = px.imshow(corr_matrix, text_auto=".2f", aspect="auto", title=f"{method.capitalize()} 相关性热力图")
                        st.plotly_chart(fig, use_container_width=True)

    # --- Tab 4: 特征交互分析 ---
    with tabs[3]:
        st.header("特征交互分析 (条件散点图)")
        df = st.session_state['processed_df']
        features = st.session_state['feature_variables']
        target = st.session_state['target_variable']
        
        col1, col2 = st.columns(2)
        with col1:
            x_axis = st.selectbox("选择X轴特征:", options=features, key="interact_x")
        with col2:
            color_axis = st.selectbox("选择着色特征:", options=[None] + features, key="interact_color")
        
        if x_axis and target:
            fig = px.scatter(df, x=x_axis, y=target, color=color_axis,
                             title=f"'{x_axis}' vs '{target}' (按 '{color_axis}' 着色)",
                             color_continuous_scale=px.colors.sequential.Viridis)
            st.plotly_chart(fig, use_container_width=True)
            
    # --- Tab 5: 特征工程 ---
    with tabs[4]:
        st.header("自定义特征工程")
        st.markdown("在此创建新特征。请使用**英文**列名，并用**英文括号和运算符**。例如: `Proppant_Fluid_Ratio = 加砂强度 / 加液强度`")
        df = st.session_state['processed_df']
        
        new_feature_name = st.text_input("新特征名称 (请使用英文):")
        formula = st.text_area("计算公式 (例如: `加砂强度 / 加液强度` 或 `(脆性指数 * 压力系数) / 2`):")
        
        if st.button("🚀 创建新特征"):
            if new_feature_name and formula:
                try:
                    new_df = df.copy()
                    new_df.eval(f"{new_feature_name} = {formula}", inplace=True)
                    st.session_state['processed_df'] = new_df
                    # 自动将新特征加入特征列表
                    if new_feature_name not in st.session_state['feature_variables']:
                        st.session_state['feature_variables'].append(new_feature_name)
                    st.success(f"新特征 '{new_feature_name}' 已成功创建并添加到数据集中！")
                    st.dataframe(st.session_state['processed_df'].head())
                except Exception as e:
                    st.error(f"公式计算失败: {e}. 请检查您的公式和列名。")

    # --- Tab 6: 模型训练与优化 ---
    with tabs[5]:
        st.header("模型选择、训练与优化")
        
        if not st.session_state.get('feature_variables') or not st.session_state.get('target_variable'):
            st.warning("请先在左侧侧边栏定义特征和目标变量。")
        else:
            df = st.session_state['processed_df']
            features = st.session_state['feature_variables']
            target = st.session_state['target_variable']
            X = df[features].select_dtypes(include=np.number)
            y = df[target]

            st.subheader("1. 验证策略选择")
            validation_method = st.radio(
                "请选择模型验证方式：",
                options=["K折交叉验证 (更可靠，较慢)", "简单划分 (快速迭代)"],
                horizontal=True,
                help="该选择将同时应用于“基准模型训练”和“贝叶斯超参数优化”。"
            )

            if validation_method == "简单划分 (快速迭代)":
                test_size = st.slider("测试集划分比例:", 0.1, 0.5, 0.2, 0.05)
            else: 
                k_folds = st.number_input("K折交叉验证折数:", 3, 20, 5, key="k_folds_input")
            
            st.subheader("2. 基准模型训练")
            model_options = st.multiselect(
                "选择要训练的基准模型:", 
                ["Linear Regression", "Lasso", "Ridge", "ElasticNet", "K-Neighbors Regressor", "SVR", 
                 "Random Forest", "Gradient Boosting", "AdaBoost", "XGBoost", "LightGBM", "MLP Regressor"], 
                default=["Random Forest", "XGBoost", "SVR"]
            )
            
            if st.button("🚀 开始训练基准模型"):
                pipelines = {
                    "Linear Regression": Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())]),
                    "Lasso": Pipeline([('scaler', StandardScaler()), ('model', Lasso(random_state=42))]),
                    "Ridge": Pipeline([('scaler', StandardScaler()), ('model', Ridge(random_state=42))]),
                    "ElasticNet": Pipeline([('scaler', StandardScaler()), ('model', ElasticNet(random_state=42))]),
                    "K-Neighbors Regressor": Pipeline([('scaler', StandardScaler()), ('model', KNeighborsRegressor())]),
                    "SVR": Pipeline([('scaler', StandardScaler()), ('model', SVR())]),
                    "Random Forest": Pipeline([('scaler', StandardScaler()), ('model', RandomForestRegressor(random_state=42))]),
                    "Gradient Boosting": Pipeline([('scaler', StandardScaler()), ('model', GradientBoostingRegressor(random_state=42))]),
                    "AdaBoost": Pipeline([('scaler', StandardScaler()), ('model', AdaBoostRegressor(random_state=42))]),
                    "XGBoost": Pipeline([('scaler', StandardScaler()), ('model', xgb.XGBRegressor(random_state=42, verbosity=0))]),
                    "LightGBM": Pipeline([('scaler', StandardScaler()), ('model', lgb.LGBMRegressor(random_state=42, verbose=-1))]),
                    "MLP Regressor": Pipeline([('scaler', StandardScaler()), ('model', MLPRegressor(random_state=42, max_iter=1000))])
                }
                
                with st.spinner(f"正在使用“{validation_method}”方式进行训练..."):
                    if validation_method == "K折交叉验证 (更可靠，较慢)":
                        # ★★★★★★★★★★★★★★★★★ 核心修改1：为交叉验证增加MAPE指标 ★★★★★★★★★★★★★★★★★
                        scoring = ['r2', 'neg_mean_absolute_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_percentage_error']
                        for name in model_options:
                            pipeline = pipelines[name]
                            cv_results = cross_validate(pipeline, X, y, cv=k_folds, scoring=scoring, n_jobs=-1)
                            pipeline.fit(X, y)
                            st.session_state['trained_models'][name] = pipeline
                            st.session_state['model_scores'][name] = {
                                "R²": f"{np.mean(cv_results['test_r2']):.3f} ± {np.std(cv_results['test_r2']):.3f}",
                                "MAE": f"{-np.mean(cv_results['test_neg_mean_absolute_error']):.3f} ± {np.std(cv_results['test_neg_mean_absolute_error']):.3f}",
                                "RMSE": f"{-np.mean(cv_results['test_neg_root_mean_squared_error']):.3f} ± {np.std(cv_results['test_neg_root_mean_squared_error']):.3f}",
                                "MAPE (%)": f"{-np.mean(cv_results['test_neg_mean_absolute_percentage_error'])*100:.2f} ± {np.std(cv_results['test_neg_mean_absolute_percentage_error'])*100:.2f}"
                            }
                            st.session_state['model_artifacts'][name] = {'pipeline': pipeline, 'features': features, 'feature_means': X.mean(), 'scaler': pipeline.named_steps['scaler']}
                    
                    else: # 简单划分
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                        for name in model_options:
                            pipeline = pipelines[name]
                            pipeline.fit(X_train, y_train)
                            y_pred = pipeline.predict(X_test)
                            
                            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                            mape_mask = y_test != 0
                            mape = np.mean(np.abs((y_test[mape_mask] - y_pred[mape_mask]) / y_test[mape_mask])) * 100 if np.any(mape_mask) else np.nan

                            st.session_state['trained_models'][name] = pipeline
                            st.session_state['model_scores'][name] = {
                                "R²": f"{r2_score(y_test, y_pred):.3f}",
                                "MAE": f"{mean_absolute_error(y_test, y_pred):.3f}",
                                "RMSE": f"{rmse:.3f}",
                                "MAPE (%)": f"{mape:.2f}" if not np.isnan(mape) else "N/A"
                            }
                            st.session_state['model_artifacts'][name] = {
                                'pipeline': pipeline, 'features': features, 'feature_means': X_train.mean(), 
                                'scaler': pipeline.named_steps['scaler'], 'X_test': X_test, 'y_test': y_test
                            }
                st.success("所有选定模型训练完成！")
                
            st.divider()
            st.subheader("3. 贝叶斯超参数优化")
            
            optimizable_models = [m for m in st.session_state.get('trained_models', {}).keys() if m != "Linear Regression"]
            if not optimizable_models:
                st.info("请先训练至少一个可优化的模型。")
            else:
                opt_model_name = st.selectbox("选择要优化的模型:", options=optimizable_models)
                n_trials = st.number_input("优化迭代次数:", 10, 500, 50)
                
                if st.button("✨ 开始优化"):
                    with st.spinner(f"正在为 {opt_model_name} 进行贝叶斯优化..."):
                        
                        def objective(trial):
                            model_map = {
                                "Lasso": Lasso(random_state=42), "Ridge": Ridge(random_state=42),
                                "ElasticNet": ElasticNet(random_state=42), "K-Neighbors Regressor": KNeighborsRegressor(),
                                "SVR": SVR(), "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
                                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                                "AdaBoost": AdaBoostRegressor(random_state=42),
                                "XGBoost": xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
                                "LightGBM": lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1),
                                "MLP Regressor": MLPRegressor(random_state=42, max_iter=1000)
                            }
                            model_obj = model_map[opt_model_name]
                            
                            params = {}
                            if opt_model_name == "Lasso":
                                params['alpha'] = trial.suggest_float('alpha', 1e-4, 1e2, log=True)
                            elif opt_model_name == "Ridge":
                                params['alpha'] = trial.suggest_float('alpha', 1e-4, 1e2, log=True)
                            elif opt_model_name == "ElasticNet":
                                params['alpha'] = trial.suggest_float('alpha', 1e-4, 1e2, log=True)
                                params['l1_ratio'] = trial.suggest_float('l1_ratio', 0, 1)
                            elif opt_model_name == "K-Neighbors Regressor":
                                params['n_neighbors'] = trial.suggest_int('n_neighbors', 1, 30)
                                params['weights'] = trial.suggest_categorical('weights', ['uniform', 'distance'])
                            elif opt_model_name == "SVR":
                                params['C'] = trial.suggest_float('C', 1e-2, 1e3, log=True)
                                params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-1, log=True)
                                params['kernel'] = trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid'])
                            elif opt_model_name == "Random Forest":
                                params['n_estimators'] = trial.suggest_int('n_estimators', 50, 1000, step=50)
                                params['max_depth'] = trial.suggest_int('max_depth', 3, 30)
                                params['min_samples_split'] = trial.suggest_int('min_samples_split', 2, 20)
                                params['min_samples_leaf'] = trial.suggest_int('min_samples_leaf', 1, 20)
                            elif opt_model_name == "Gradient Boosting":
                                params['n_estimators'] = trial.suggest_int('n_estimators', 50, 500, step=50)
                                params['max_depth'] = trial.suggest_int('max_depth', 2, 10)
                                params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
                            elif opt_model_name == "AdaBoost":
                                params['n_estimators'] = trial.suggest_int('n_estimators', 10, 200)
                                params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 1.0, log=True)
                            elif opt_model_name == "XGBoost":
                                params['n_estimators'] = trial.suggest_int('n_estimators', 50, 1000, step=50)
                                params['max_depth'] = trial.suggest_int('max_depth', 3, 10)
                                params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
                                params['subsample'] = trial.suggest_float('subsample', 0.6, 1.0)
                                params['colsample_bytree'] = trial.suggest_float('colsample_bytree', 0.6, 1.0)
                            elif opt_model_name == "LightGBM":
                                params['n_estimators'] = trial.suggest_int('n_estimators', 50, 1000, step=50)
                                params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
                                params['num_leaves'] = trial.suggest_int('num_leaves', 20, 300)
                            elif opt_model_name == "MLP Regressor":
                                params['hidden_layer_sizes'] = trial.suggest_categorical('hidden_layer_sizes', [(50,), (100,), (50, 50), (100, 50, 25)])
                                params['alpha'] = trial.suggest_float('alpha', 1e-5, 1e-1, log=True)
                                params['learning_rate_init'] = trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True)

                            pipeline = Pipeline([('scaler', StandardScaler()), ('model', model_obj.set_params(**params))])
                            
                            if validation_method == "K折交叉验证 (更可靠，较慢)":
                                cv_results = cross_validate(pipeline, X, y, cv=k_folds, scoring='r2', n_jobs=-1)
                                score = np.mean(cv_results['test_score'])
                            else:
                                X_train_opt, X_test_opt, y_train_opt, y_test_opt = train_test_split(X, y, test_size=test_size, random_state=42)
                                pipeline.fit(X_train_opt, y_train_opt)
                                score = pipeline.score(X_test_opt, y_test_opt)
                            return score

                        study = optuna.create_study(direction='maximize')
                        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
                        
                        best_params = study.best_params
                        final_model_pipeline = st.session_state['trained_models'][opt_model_name]
                        final_model_pipeline.named_steps['model'].set_params(**best_params)
                        final_model_pipeline.fit(X, y)

                        st.session_state['optimized_model'] = {
                            'name': f"优化后的 {opt_model_name}",
                            'pipeline': final_model_pipeline,
                            'params': best_params,
                            'score': {f"R² ({validation_method.split(' ')[0]})": f"{study.best_value:.3f}"},
                            'artifacts': {'pipeline': final_model_pipeline, 'features': features, 'feature_means': X.mean(), 'scaler': final_model_pipeline.named_steps['scaler']}
                        }
                    st.success(f"{opt_model_name} 优化完成！")
    # --- Tab 7: 模型评估 ---
    with tabs[6]:
        st.header("模型性能评估与诊断")
        
        # --- 1. 模型性能指标对比 ---
        if st.session_state.get('model_scores'):
            st.subheader("基准模型性能对比")
            scores_df = pd.DataFrame(st.session_state['model_scores']).T
            st.dataframe(scores_df)
        
        if st.session_state.get('optimized_model'):
            st.subheader("优化后模型结果")
            opt_model_info = st.session_state['optimized_model']
            
            st.markdown(f"**最优模型**: {opt_model_info['name']}")
            for metric, value in opt_model_info['score'].items():
                st.markdown(f"**{metric}**: {value}")
            st.markdown("**最佳超参数**:")
            st.json(opt_model_info['params'])
        
        st.divider()

        # --- 2. 可视化诊断与特征重要性分析 ---
        st.subheader("可视化诊断与特征重要性")
        
        # 整合所有已训练的模型到一个字典中供选择
        all_trained_pipelines = st.session_state.get('trained_models', {})
        if st.session_state.get('optimized_model'):
            opt_info = st.session_state['optimized_model']
            if opt_info and opt_info.get('name') and opt_info.get('pipeline'):
                all_trained_pipelines[opt_info['name']] = opt_info['pipeline']

        if not all_trained_pipelines:
            st.warning("尚未训练任何模型。")
        else:
            model_to_diagnose_name = st.selectbox(
                "请选择要进行详细诊断的模型:",
                options=list(all_trained_pipelines.keys())
            )
            
            pipeline_to_diagnose = all_trained_pipelines.get(model_to_diagnose_name)
            
            if pipeline_to_diagnose:
                # --- 可视化诊断图 (预测vs真实, 残差图) ---
                # 优先使用简单划分时保存的测试集
                artifacts_name = model_to_diagnose_name if "优化后" not in model_to_diagnose_name else model_to_diagnose_name.replace("优化后的 ", "").strip()
                artifacts = st.session_state.get('model_artifacts', {}).get(artifacts_name)

                if artifacts and 'X_test' in artifacts and 'y_test' in artifacts:
                    X_test_diag = artifacts['X_test']
                    y_test_diag = artifacts['y_test']
                else:
                    st.info("提示：当前模型使用K折交叉验证进行评估。为进行可视化诊断，将使用一次性的80/20数据划分。")
                    df_diag = st.session_state['processed_df']
                    features_diag = st.session_state['feature_variables']
                    target_diag = st.session_state['target_variable']
                    X_diag = df_diag[features_diag].select_dtypes(include=np.number)
                    y_diag = df_diag[target_diag]
                    _, X_test_diag, _, y_test_diag = train_test_split(X_diag, y_diag, test_size=0.2, random_state=42)

                y_pred_diag = pipeline_to_diagnose.predict(X_test_diag)
                
                plot_df = pd.DataFrame({'真实值 (Actual)': y_test_diag, '预测值 (Predicted)': y_pred_diag, '残差 (Residual)': y_test_diag - y_pred_diag})
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("##### 预测值 vs. 真实值")
                    fig1 = px.scatter(plot_df, x='真实值 (Actual)', y='预测值 (Predicted)', marginal_x="histogram", marginal_y="histogram", hover_data=[plot_df.index], title="预测值 vs. 真实值散点图")
                    fig1.add_trace(go.Scatter(x=[plot_df['真实值 (Actual)'].min(), plot_df['真实值 (Actual)'].max()], y=[plot_df['真实值 (Actual)'].min(), plot_df['真实值 (Actual)'].max()], mode='lines', line=dict(color='red', dash='dash'), name='完美预测线'))
                    st.plotly_chart(fig1, use_container_width=True)

                with col2:
                    st.markdown("##### 残差图")
                    fig2 = px.scatter(plot_df, x='预测值 (Predicted)', y='残差 (Residual)', marginal_y="histogram", hover_data=[plot_df.index], title="残差分布图")
                    fig2.add_hline(y=0, line_dash="dash", line_color="red")
                    st.plotly_chart(fig2, use_container_width=True)
                # ★★★★★★★★★★★★★★★★★ 核心修改：新增折线对比图 ★★★★★★★★★★★★★★★★★
                st.markdown("---")
                st.markdown("##### 真实值 vs. 预测值折线对比")
                
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(
                    y=plot_df['真实值 (Actual)'],
                    mode='lines+markers',
                    name='真实值 (Actual)',
                    line=dict(color='dodgerblue')
                ))
                fig3.add_trace(go.Scatter(
                    y=plot_df['预测值 (Predicted)'],
                    mode='lines+markers',
                    name='预测值 (Predicted)',
                    line=dict(color='crimson', dash='dash')
                ))
                fig3.update_layout(
                    title="逐个样本的真实值与预测值对比",
                    xaxis_title="测试集样本索引 (Sample Index)",
                    yaxis_title="产量 (Production)"
                )
                st.plotly_chart(fig3, use_container_width=True)
                # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
                
                # --- 特征重要性分析 ---
                st.markdown("---")
                st.markdown("##### 特征重要性分析")

                final_estimator = pipeline_to_diagnose.named_steps['model']
                
                # 从artifacts中获取正确的X和y
                if artifacts:
                    model_features = artifacts['features']
                    X_eval = st.session_state['processed_df'][model_features].select_dtypes(include=np.number)
                    y_eval = st.session_state['processed_df'][st.session_state['target_variable']]

                    def plot_feature_importance(model, features_df, target_series):
                        if hasattr(model, 'coef_'):
                            st.markdown("###### 模型系数 (Model Coefficients)")
                            importances = model.coef_
                            if len(importances) == len(features_df.columns):
                                importance_df = pd.DataFrame({'Feature': features_df.columns, 'Importance': importances}).sort_values(by='Importance', key=abs, ascending=True)
                                fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h', title="线性模型系数")
                                st.plotly_chart(fig, use_container_width=True)
                        elif hasattr(model, 'feature_importances_'):
                            st.markdown("###### 内置特征重要性 (Built-in Feature Importances)")
                            importances = model.feature_importances_
                            if hasattr(model, 'feature_names_in_'):
                                feature_names = model.feature_names_in_
                            else:
                                feature_names = features_df.columns
                            if len(importances) == len(feature_names):
                                importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=True)
                                fig = px.bar(importance_df.tail(20), x='Importance', y='Feature', orientation='h', title="树模型特征重要性 (Top 20)")
                                st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.markdown("###### 排列重要性 (Permutation Importance)")
                            st.info("对于当前模型，正在计算排列重要性...")
                            with st.spinner("计算中..."):
                                result = permutation_importance(pipeline_to_diagnose, features_df, target_series, n_repeats=10, random_state=42, n_jobs=-1)
                                perm_importances = pd.DataFrame({'Feature': features_df.columns, 'Importance': result.importances_mean}).sort_values('Importance', ascending=True)
                                fig = px.bar(perm_importances.tail(20), x='Importance', y='Feature', orientation='h', title="排列重要性 (Top 20)")
                                st.plotly_chart(fig, use_container_width=True)
                    
                    plot_feature_importance(final_estimator, X_eval, y_eval)
                else:
                    st.error(f"未能找到模型 '{model_to_diagnose_name}' 的配套组件(artifacts)，无法分析特征重要性。")
# --- Tab 8: PDP 分析中心 ---
    with tabs[7]:
        st.header("深入探索：部分依赖图 (PDP) 分析中心")
        st.markdown("PDP图（Partial Dependence Plot）用于展示一个或两个特征如何影响模型的全局平均预测结果，帮助我们理解模型的决策规律。")

        # ★★★★★★★★★★★★★★★★★ 核心修改1：构建统一、安全的可选模型列表 ★★★★★★★★★★★★★★★★★
        available_model_names = list(st.session_state.get('trained_models', {}).keys())
        if st.session_state.get('optimized_model'):
            opt_model_info = st.session_state['optimized_model']
            if opt_model_info and opt_model_info.get('name'):
                if opt_model_info['name'] not in available_model_names:
                    available_model_names.append(opt_model_info['name'])

        if not available_model_names:
            st.warning("请先在“模型训练与优化”选项卡中训练至少一个模型。")
        else:
            model_to_analyze_name = st.selectbox(
                "请选择要进行PDP分析的模型:", 
                options=available_model_names,
                index=len(available_model_names) - 1
            )
            
            # ★★★★★★★★★★★★★★★★★ 核心修改2：智能检索配套组件 ★★★★★★★★★★★★★★★★★
            pipeline_to_analyze = None
            artifacts_to_analyze = None
            if "优化后" in model_to_analyze_name:
                if st.session_state.get('optimized_model') and st.session_state['optimized_model'].get('name') == model_to_analyze_name:
                    pipeline_to_analyze = st.session_state['optimized_model']['pipeline']
                    artifacts_to_analyze = st.session_state['optimized_model']['artifacts']
            else:
                pipeline_to_analyze = st.session_state.get('trained_models', {}).get(model_to_analyze_name)
                artifacts_to_analyze = st.session_state.get('model_artifacts', {}).get(model_to_analyze_name)
            # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

            if pipeline_to_analyze and artifacts_to_analyze:
                model_features = artifacts_to_analyze['features']
                X_pdp = st.session_state['processed_df'][model_features].select_dtypes(include=np.number)

                tool1, tool2, tool3 = st.tabs(["📊 单特征影响趋势 (1D PDP)", "🌐 双特征交互分析 (2D PDP)", "🔍 高级三特征条件分析"])

                # --- 工具一：单特征PDP ---
                with tool1:
                    st.subheader("单特征影响趋势")
                    feature_to_plot_1d = st.selectbox('请选择要分析的单个特征：', options=model_features, key="pdp_1d")
                    if st.button("生成1D PDP图"):
                        with st.spinner("正在计算并绘制1D PDP图..."):
                            matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
                            matplotlib.rcParams['axes.unicode_minus'] = False
                            fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
                            display = PartialDependenceDisplay.from_estimator(pipeline_to_analyze, X_pdp, features=[feature_to_plot_1d], ax=ax)
                            ax.set_title(f"特征 '{feature_to_plot_1d}' 的部分依赖图", fontsize=16)
                            buf = io.BytesIO()
                            fig.savefig(buf, format="png", bbox_inches='tight')
                            st.image(buf)
                            plt.close(fig)

                # --- 工具二：双特征PDP ---
                with tool2:
                    st.subheader("双特征交互分析")
                    col_2d_1, col_2d_2 = st.columns(2)
                    with col_2d_1:
                        feature_x_2d = st.selectbox('请选择第一个特征 (X轴):', options=model_features, key='pdp_2d_x_new')
                    with col_2d_2:
                        feature_y_2d = st.selectbox('请选择第二个特征 (Y轴):', options=model_features, key='pdp_2d_y_new', index=min(1, len(model_features)-1))
                    
                    if st.button("生成2D PDP热力图"):
                        if feature_x_2d == feature_y_2d:
                            st.warning("请选择两个不同的特征。")
                        else:
                            with st.spinner("正在计算并绘制2D PDP热力图..."):
                                matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
                                matplotlib.rcParams['axes.unicode_minus'] = False
                                fig, ax = plt.subplots(figsize=(8, 7), dpi=100)
                                display = PartialDependenceDisplay.from_estimator(pipeline_to_analyze, X_pdp, features=[(feature_x_2d, feature_y_2d)], ax=ax)
                                ax.set_title(f"'{feature_x_2d}' 与 '{feature_y_2d}' 的交互作用图", fontsize=16)
                                st.pyplot(fig)
                                plt.close(fig)

                # --- 工具三：三特征条件PDP ---
                with tool3:
                    st.subheader("高级三特征条件分析")
                    col_3d_1, col_3d_2, col_3d_3 = st.columns(3)
                    with col_3d_1:
                        feature_x_3d = st.selectbox('核心特征 (X轴):', options=model_features, key='pdp_cond_x_new')
                    with col_3d_2:
                        feature_y_3d = st.selectbox('核心特征 (Y轴):', options=model_features, key='pdp_cond_y_new', index=min(1, len(model_features)-1))
                    with col_3d_3:
                        feature_z_3d = st.selectbox('条件特征:', options=model_features, key='pdp_cond_z_new', index=min(2, len(model_features)-1))
                    
                    if st.button("生成条件PDP对比图"):
                        if len(set([feature_x_3d, feature_y_3d, feature_z_3d])) < 3:
                            st.warning("🚨 请确保您选择了三个互不相同的特征。")
                        else:
                            with st.spinner("正在计算并绘制条件PDP对比图..."):
                                p33 = X_pdp[feature_z_3d].quantile(0.33)
                                p66 = X_pdp[feature_z_3d].quantile(0.66)
                                datasets = {
                                    f"低 {feature_z_3d} 区间 (< {p33:.2f})": X_pdp[X_pdp[feature_z_3d] < p33],
                                    f"中 {feature_z_3d} 区间": X_pdp[(X_pdp[feature_z_3d] >= p33) & (X_pdp[feature_z_3d] < p66)],
                                    f"高 {feature_z_3d} 区间 (>= {p66:.2f})": X_pdp[X_pdp[feature_z_3d] >= p66],
                                }
                                
                                plot_cols = st.columns(3)
                                for i, (title, data_subset) in enumerate(datasets.items()):
                                    with plot_cols[i]:
                                        st.markdown(f"**{title}**")
                                        if data_subset.empty:
                                            st.info("数据子集为空。")
                                            continue
                                        
                                        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
                                        matplotlib.rcParams['axes.unicode_minus'] = False
                                        fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
                                        try:
                                            PartialDependenceDisplay.from_estimator(pipeline_to_analyze, data_subset, features=[(feature_x_3d, feature_y_3d)], ax=ax)
                                            st.pyplot(fig)
                                            plt.close(fig)
                                        except Exception as e:
                                            st.error(f"绘图失败: {e}")
            else:
                st.error(f"未能找到模型 '{model_to_analyze_name}' 的配套组件(artifacts)，无法进行分析。")

    # --- Tab 9: 模型应用 ---
    with tabs[8]:
        st.header("新样本产能预测")
        
        # ★★★★★★★★★★★★★★★★★ 核心修改1：构建统一、安全的可选模型列表 ★★★★★★★★★★★★★★★★★
        # 1. 先获取所有基准模型的名字
        available_model_names = list(st.session_state.get('trained_models', {}).keys())
        
        # 2. 检查是否存在优化后的模型，如果存在，则将其名字也加入列表
        if st.session_state.get('optimized_model'):
            opt_model_info = st.session_state['optimized_model']
            if opt_model_info and opt_model_info.get('name'):
                 # 确保名字唯一
                if opt_model_info['name'] not in available_model_names:
                    available_model_names.append(opt_model_info['name'])

        if not available_model_names:
            st.warning("请先在“模型训练与优化”选项卡中训练至少一个模型。")
        else:
            model_to_apply_name = st.selectbox(
                "请选择用于预测的模型:", 
                options=available_model_names,
                index=len(available_model_names) - 1 # 默认选择最新的模型
            )
            
            uploaded_new_data = st.file_uploader("上传需要预测的新样本数据 (CSV/Excel):", type=['csv', 'xlsx'], key="apply_upload")
            
            if uploaded_new_data:
                try:
                    new_df = pd.read_csv(uploaded_new_data) if uploaded_new_data.name.endswith('.csv') else pd.read_excel(uploaded_new_data)
                    st.subheader("新样本数据预览")
                    st.dataframe(new_df.head())

                    if st.button("开始预测"):
                        with st.spinner("正在对新样本进行预测..."):
                            
                            # ★★★★★★★★★★★★★★★★★ 核心修改2：智能检索配套组件 ★★★★★★★★★★★★★★★★★
                            artifacts = None
                            # 1. 判断模型类型
                            if "优化后" in model_to_apply_name:
                                # 2a. 如果是优化模型，从 'optimized_model' 中获取 artifacts
                                if st.session_state.get('optimized_model') and st.session_state['optimized_model'].get('name') == model_to_apply_name:
                                    artifacts = st.session_state['optimized_model']['artifacts']
                            else:
                                # 2b. 如果是基准模型，从 'model_artifacts' 中获取 artifacts
                                artifacts = st.session_state.get('model_artifacts', {}).get(model_to_apply_name)
                            # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

                            if artifacts:
                                pipeline_to_apply = artifacts['pipeline']
                                required_features = artifacts['features']
                                feature_means = artifacts['feature_means']
                                
                                # 一致性预处理
                                predict_df = new_df.copy()
                                for col in required_features:
                                    if col not in predict_df.columns:
                                        predict_df[col] = feature_means.get(col, 0)
                                predict_df = predict_df[required_features]
                                predict_df.fillna(feature_means, inplace=True)

                                predictions = pipeline_to_apply.predict(predict_df)
                                
                                result_df = new_df.copy()
                                result_df['预测产量'] = predictions
                                
                                st.subheader("预测结果")
                                st.dataframe(result_df)
                                
                                # 智能可视化
                                target_variable = st.session_state.get('target_variable')
                                if target_variable and target_variable in result_df.columns:
                                    st.subheader("真实值 vs. 预测值 折线对比")
                                    plot_df_apply = pd.DataFrame({'真实值 (Actual)': result_df[target_variable], '预测值 (Predicted)': result_df['预测产量']}).reset_index(drop=True)
                                    fig = go.Figure()
                                    fig.add_trace(go.Scatter(y=plot_df_apply['真实值 (Actual)'], mode='lines+markers', name='真实值'))
                                    fig.add_trace(go.Scatter(y=plot_df_apply['预测值 (Predicted)'], mode='lines+markers', name='预测值', line=dict(dash='dash')))
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.subheader("预测产量分布")
                                    fig = px.histogram(result_df, x='预测产量', title="预测产量分布直方图")
                                    st.plotly_chart(fig, use_container_width=True)
                                
                                csv = result_df.to_csv(index=False).encode('utf-8-sig')
                                st.download_button("下载预测结果 (CSV)", csv, 'prediction_results.csv', 'text/csv')
                            else:
                                st.error(f"未能找到模型 '{model_to_apply_name}' 的配套组件(artifacts)，无法进行预测。")
                except Exception as e:
                    st.error(f"预测过程中发生错误: {e}")