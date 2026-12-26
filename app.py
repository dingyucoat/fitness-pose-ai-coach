#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===========================================================
健身姿态检测 + 训练数据记录 + AI训练报告系统
===========================================================
基于Streamlit的智慧体育综合创新作品

功能模块：
1. 数据录入 - 添加训练记录
2. 姿态检测 - 图片/视频/摄像头实时检测
3. 数据查询 - 筛选和查看训练记录
4. 统计可视化 - 图表展示训练数据
5. AI报告生成 - 调用Ollama大模型生成分析报告
6. 数据导出 - 导出训练数据

技术栈：
- MediaPipe: 人体姿态检测
- Pandas: 数据管理
- Matplotlib/Seaborn: 数据可视化
- Streamlit: Web界面
- Ollama: 本地大模型

运行命令：
streamlit run app.py

依赖安装：
pip install streamlit pandas numpy opencv-python matplotlib seaborn requests pillow mediapipe
===========================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import cv2
from datetime import datetime, timedelta
import os
import sys
import tempfile
from pathlib import Path
import random
from threading import Lock
import time

# 导入自定义模块
from pose_detect import PoseDetector, process_image, process_video, calculate_pose_metrics
from ollama_api import OllamaAPI

# 全局变量用于摄像头检测
detector_lock = Lock()
shared_detector = None
last_analysis = None
analysis_lock = Lock()

# ============================================================
# 配置
# ============================================================

# 页面配置
st.set_page_config(
    page_title="健身姿态检测+AI训练报告系统",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 数据文件路径
DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "fitness_records.csv"

# 确保数据目录存在
DATA_DIR.mkdir(exist_ok=True)

# ============================================================
# 数据管理函数
# ============================================================

def load_data() -> pd.DataFrame:
    """
    加载训练数据
    
    Returns:
        pd.DataFrame: 训练记录数据
    """
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)
    else:
        # 返回空DataFrame（包含预设字段）
        return pd.DataFrame(columns=[
            "record_id", "train_date", "action_name", "train_duration",
            "action_score", "train_times", "feel", "remark"
        ])


def save_data(df: pd.DataFrame):
    """
    保存训练数据到CSV文件
    
    Args:
        df: 训练记录DataFrame
    """
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")


def get_next_id(df: pd.DataFrame) -> int:
    """
    获取下一个记录ID
    
    Args:
        df: 训练记录DataFrame
        
    Returns:
        int: 下一个可用的ID
    """
    if df.empty:
        return 1
    return int(df["record_id"].max()) + 1


# ============================================================
# 页面样式
# ============================================================

# 自定义CSS样式
st.markdown("""
<style>
    /* 主标题样式 */
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    /* 副标题样式 */
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* 卡片样式 */
    .stCard {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    /* 成功消息 */
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    /* 警告消息 */
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 主程序
# ============================================================

def main():
    """主程序入口"""
    
    # 标题
    st.markdown('<h1 class="main-title">💪 健身姿态检测 + AI训练报告系统</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">基于MediaPipe姿态估计 + Ollama大模型的智慧体育分析平台</p>', unsafe_allow_html=True)
    
    # 加载数据
    df = load_data()
    
    # 创建标签页
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📝 数据录入",      # 1. 添加训练记录
        "🎥 姿态检测",      # 2. 实时姿态检测
        "🔍 数据查询",      # 3. 筛选记录
        "📈 统计可视化",    # 4. 图表展示
        "🤖 AI报告生成",    # 5. 大模型分析
        "📥 数据导出"       # 6. 下载数据
    ])
    
    # ============================================================
    # 标签页1：数据录入
    # ============================================================
    with tab1:
        st.header("📝 训练数据录入")
        st.markdown("---")
        
        # 创建录入表单
        with st.form("add_record_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            
            with col1:
                train_date = st.date_input(
                    "📅 训练日期",
                    value=datetime.now().date(),
                    help="选择训练日期"
                )
                
                action_name = st.selectbox(
                    "🏋️ 训练动作",
                    options=["深蹲", "俯卧撑", "平板支撑", "弓步", "开合跳", "其他"],
                    help="选择训练的动作类型"
                )
                
                train_duration = st.number_input(
                    "⏱️ 训练时长（分钟）",
                    min_value=1,
                    max_value=180,
                    value=30,
                    step=5,
                    help="输入训练时长"
                )
            
            with col2:
                action_score = st.slider(
                    "⭐ 姿态标准分（0-100）",
                    min_value=0,
                    max_value=100,
                    value=80,
                    step=5,
                    help="根据动作标准程度打分"
                )
                
                train_times = st.number_input(
                    "🔢 动作完成次数",
                    min_value=0,
                    max_value=1000,
                    value=20,
                    step=5,
                    help="完成的动作次数（平板支撑等计时动作填1）"
                )
                
                feel = st.selectbox(
                    "😊 身体感受",
                    options=["优秀", "良好", "一般", "较差", "休息"],
                    help="训练后的身体感受"
                )
            
            # 备注
            remark = st.text_area(
                "📝 备注",
                placeholder="可以记录训练细节、注意事项等...",
                help="可选的备注信息"
            )
            
            # 提交按钮
            submitted = st.form_submit_button(
                "✅ 提交记录",
                use_container_width=True,
                type="primary"
            )
            
            if submitted:
                # 创建新记录
                new_record = pd.DataFrame([{
                    "record_id": get_next_id(df),
                    "train_date": train_date.strftime("%Y-%m-%d"),
                    "action_name": action_name,
                    "train_duration": train_duration,
                    "action_score": action_score,
                    "train_times": train_times,
                    "feel": feel,
                    "remark": remark
                }])
                
                # 追加到现有数据
                df = pd.concat([df, new_record], ignore_index=True)
                
                # 保存到文件
                save_data(df)
                
                st.success("✅ 训练记录已保存！")
                st.balloons()
        
        # CSV文件导入功能
        st.markdown("---")
        st.subheader("📥 从CSV文件导入数据")
        st.markdown("""
            **使用说明**：
            1. 准备CSV文件，包含以下列：`train_date`, `action_name`, `train_duration`, `action_score`, `train_times`, `feel`, `remark`
            2. `train_date`格式：YYYY-MM-DD
            3. `action_score`范围：0-100
            4. 点击下方按钮上传CSV文件
        """)
        
        uploaded_file = st.file_uploader("选择CSV文件", type=["csv"])
        
        if uploaded_file is not None:
            try:
                # 读取CSV文件
                import io
                csv_data = pd.read_csv(uploaded_file)
                
                # 验证必要列是否存在
                required_columns = ["train_date", "action_name", "train_duration", "action_score", "train_times", "feel"]
                if not all(col in csv_data.columns for col in required_columns):
                    st.error(f"❌ CSV文件缺少必要列！需要包含：{', '.join(required_columns)}")
                else:
                    # 预览数据
                    st.subheader("📊 预览数据")
                    st.dataframe(csv_data.head(), use_container_width=True)
                    
                    # 确认导入
                    if st.button("✅ 确认导入"):
                        # 添加record_id
                        csv_data["record_id"] = [get_next_id(df) + i for i in range(len(csv_data))]
                        
                        # 确保remark列存在
                        if "remark" not in csv_data.columns:
                            csv_data["remark"] = ""
                        
                        # 追加到现有数据
                        df = pd.concat([df, csv_data], ignore_index=True)
                        
                        # 保存到文件
                        save_data(df)
                        
                        st.success(f"✅ 成功导入 {len(csv_data)} 条记录！")
                        st.balloons()
                        
            except Exception as e:
                st.error(f"❌ 导入失败：{str(e)}")
        
        # 显示最近记录
        st.markdown("---")
        st.subheader("📋 最近训练记录")
        
        if not df.empty:
            # 显示最新5条记录
            recent_records = df.tail(5).sort_values("train_date", ascending=False)
            st.dataframe(
                recent_records,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("暂无训练记录，请添加第一条记录！")
    
    # ============================================================
    # 标签页2：姿态检测
    # ============================================================
    with tab2:
        st.header("🎥 姿态检测与评分")
        st.markdown("---")
        
        # 检测模式选择
        detection_mode = st.radio(
            "选择检测模式",
            options=["🖼️ 图片检测", "🎬 视频检测"],
            horizontal=True,
            help="选择检测输入类型"
        )
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # 动作选择
            action_name = st.selectbox(
                "🏋️ 选择动作类型",
                options=["深蹲", "俯卧撑", "平板支撑", "弓步", "开合跳", "自动检测"],
                help="选择要检测的动作类型"
            )
            
            # 文件上传或摄像头设置
            uploaded_file = None
            if detection_mode == "🖼️ 图片检测":
                uploaded_file = st.file_uploader(
                    "上传图片",
                    type=["jpg", "jpeg", "png"],
                    help="支持JPG、PNG格式"
                )
            elif detection_mode == "🎬 视频检测":
                uploaded_file = st.file_uploader(
                    "上传视频",
                    type=["mp4", "avi", "mov"],
                    help="支持MP4、AVI、MOV格式"
                )
            
            # 开始检测按钮（仅图片和视频模式）
            detect_button = None
            if detection_mode != "📷 摄像头检测":
                detect_button = st.button(
                    "🔍 开始检测",
                    use_container_width=True,
                    type="primary"
                )
        
        with col2:
            if detect_button and uploaded_file is not None:
                with st.spinner("正在检测..."):
                    try:
                        # 保存临时文件
                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=Path(uploaded_file.name).suffix
                        ) as tmp_file:
                            tmp_file.write(uploaded_file.getvalue())
                            tmp_path = tmp_file.name
                        
                        # 检测
                        if detection_mode == "🖼️ 图片检测":
                            score, annotated, analysis = process_image(
                                tmp_path,
                                None if action_name == "自动检测" else action_name
                            )
                            
                            if annotated is not None:
                                st.image(annotated, caption="姿态检测结果", use_container_width=True)
                                
                                # 显示分析结果
                                if analysis:
                                    col_a, col_b = st.columns(2)
                                    with col_a:
                                        st.metric("📊 综合评分", f"{analysis.score}/100")
                                        st.write(f"**运动类型**: {analysis.motion_type}")
                                    
                                    with col_b:
                                        st.write("**改进建议**:")
                                        for fb in analysis.feedback:
                                            st.write(f"- {fb}")
                                    
                                    # 自动保存到训练记录
                                    new_record = pd.DataFrame([{
                                        "record_id": get_next_id(df),
                                        "train_date": datetime.now().strftime("%Y-%m-%d"),
                                        "action_name": analysis.motion_type,
                                        "train_duration": 30,
                                        "action_score": analysis.score,
                                        "train_times": 1,
                                        "feel": "良好",
                                        "remark": f"图片检测记录，评分{analysis.score}分"
                                    }])
                                    df = pd.concat([df, new_record], ignore_index=True)
                                    save_data(df)
                                    st.success("✅ 已自动保存到训练记录！")
                                else:
                                    st.warning("未能识别姿态，请上传更清晰的照片")
                            else:
                                st.error("❌ 检测失败")
                        
                        else:  # 视频检测
                            # 处理完整视频（移除max_frames限制）
                            # 传递动作名称参数，用于正确计数
                            video_action_name = None if action_name == "自动检测" else action_name
                            avg_score, frame_count, analyses, repetition_count, motion_duration, overall_comment, suggestions = process_video(tmp_path, video_action_name)
                            
                            st.success(f"✅ 视频分析完成！分析了 {frame_count} 帧")
                            
                            # 获取主要运动类型
                            most_common = "未知"
                            if analyses:
                                motion_types = [a.motion_type for a in analyses]
                                most_common = max(set(motion_types), key=motion_types.count)
                            
                            # 使用批量分析返回的综合评价和改进建议
                            evaluation = overall_comment if overall_comment else "分析完成"
                            feedback = suggestions if suggestions else []
                            
                            # 显示分析结果
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.metric("📊 平均评分", f"{avg_score}/100")
                                st.write(f"**分析帧数**: {frame_count}")
                                st.write(f"**动作计数**: {repetition_count}次")
                            
                            with col_b:
                                st.write(f"**主要运动类型**: {most_common}")
                                st.write(f"**运动时长**: {motion_duration:.2f}秒")
                            
                            # 显示评价
                            st.markdown("---")
                            st.subheader("📝 姿态评价")
                            st.write(f"**总体评价**: {evaluation}")
                            
                            # 显示改进建议
                            if feedback:
                                st.write("**改进建议**:")
                                for fb in feedback[:5]:
                                    st.write(f"  - {fb}")
                            else:
                                st.write("**改进建议**: 继续保持，加油！")
                            
                            # 将改进建议转换为字符串（用于保存）
                            feedback_str = "; ".join(feedback[:5]) if feedback else "继续保持，加油！"
                            
                            # 自动保存到训练记录（时长以分钟为单位，保留一位小数）
                            train_duration_minutes = round(motion_duration / 60, 1) if motion_duration > 0 else 0.1
                            new_record = pd.DataFrame([{
                                "record_id": get_next_id(df),
                                "train_date": datetime.now().strftime("%Y-%m-%d"),
                                "action_name": most_common,
                                "train_duration": train_duration_minutes,  # 视频时长（分钟）
                                "action_score": avg_score,
                                "train_times": repetition_count,  # 完成运动次数
                                "feel": "良好",
                                "remark": f"评价: {evaluation}; 建议: {feedback_str}"  # 姿态评价
                            }])
                            df = pd.concat([df, new_record], ignore_index=True)
                            save_data(df)
                            st.success("✅ 视频分析完成！结果已自动保存到训练记录。")
                        
                        # 清理临时文件
                        os.unlink(tmp_path)
                        
                    except Exception as e:
                        st.error(f"❌ 检测出错：{str(e)}")
            else:
                st.info("👆 请上传图片或视频，然后点击「开始检测」")
                
                # 显示示例说明
                st.markdown("""
                ### 📌 使用说明
                
                1. **选择动作类型**：从下拉菜单选择要检测的运动类型
                2. **上传文件**：上传健身动作的图片或视频
                3. **开始检测**：点击按钮进行姿态分析
                4. **保存记录**：检测完成后可保存到训练记录
                
                ### 🏋️ 支持的动作类型
                
                - **深蹲**：检测膝盖弯曲角度和躯干姿态
                - **俯卧撑**：检测肘部角度和身体平直度
                - **平板支撑**：检测身体成一条直线的程度
                - **弓步**：检测前后腿的角度和稳定性

                """)
    
    # ============================================================
    # 标签页3：数据查询
    # ============================================================
    with tab3:
        st.header("🔍 训练记录查询")
        st.markdown("---")
        
        if df.empty:
            st.warning("暂无训练记录！")
        else:
            # 筛选条件
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # 日期范围筛选
                date_range = st.date_input(
                    "📅 日期范围",
                    value=(df["train_date"].min(), df["train_date"].max()) if not df.empty else (datetime.now().date() - timedelta(days=30), datetime.now().date()),
                    help="选择查询的日期范围"
                )
            
            with col2:
                # 动作类型筛选
                action_filter = st.multiselect(
                    "🏋️ 动作类型",
                    options=df["action_name"].unique().tolist(),
                    default=[],
                    help="选择要查询的动作类型（留空显示所有）"
                )
            
            with col3:
                # 感受筛选
                feel_filter = st.multiselect(
                    "😊 身体感受",
                    options=df["feel"].unique().tolist(),
                    default=[],
                    help="选择要查询的感受类型（留空显示所有）"
                )
            
            # 应用筛选
            filtered_df = df.copy()
            
            # 日期筛选
            if len(date_range) == 2:
                start_date, end_date = date_range
                filtered_df = filtered_df[
                    (pd.to_datetime(filtered_df["train_date"]) >= pd.to_datetime(start_date)) &
                    (pd.to_datetime(filtered_df["train_date"]) <= pd.to_datetime(end_date))
                ]
            
            # 动作类型筛选
            if action_filter:
                filtered_df = filtered_df[filtered_df["action_name"].isin(action_filter)]
            
            # 感受筛选
            if feel_filter:
                filtered_df = filtered_df[filtered_df["feel"].isin(feel_filter)]
            
            # 显示统计
            st.markdown("---")
            col_a, col_b, col_c, col_d = st.columns(4)
            
            with col_a:
                st.metric("📊 记录数", len(filtered_df))
            
            with col_b:
                if not filtered_df.empty:
                    st.metric("📅 训练天数", filtered_df["train_date"].nunique())
            
            with col_c:
                if not filtered_df.empty:
                    st.metric("⏱️ 总时长", f"{filtered_df['train_duration'].sum()}分钟")
            
            with col_d:
                if not filtered_df.empty:
                    st.metric("⭐ 平均评分", f"{filtered_df['action_score'].mean():.1f}")
            
            # 显示数据表格
            st.markdown("---")
            st.subheader(f"📋 查询结果（共 {len(filtered_df)} 条记录）")
            
            # 排序选项
            sort_col = st.selectbox(
                "🔽 排序方式",
                options=["train_date", "action_score", "train_duration"],
                format_func=lambda x: {
                    "train_date": "按日期",
                    "action_score": "按评分",
                    "train_duration": "按时长"
                }[x]
            )
            
            sort_order = st.radio(
                "顺序",
                options=["desc", "asc"],
                format_func=lambda x: "📉 降序" if x == "desc" else "📈 升序",
                horizontal=True
            )
            
            # 排序并显示
            display_df = filtered_df.sort_values(sort_col, ascending=(sort_order == "asc"))
            
            # 显示数据表格（不显示操作列）
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )
            
            # 修改和删除功能
            st.markdown("---")
            st.subheader("✏️ 编辑或删除记录")
            
            # 选择要操作的记录ID
            selected_id = st.number_input(
                "输入要操作的记录ID",
                min_value=1,
                max_value=int(df["record_id"].max()) if not df.empty else 1,
                value=1,
                step=1,
                help="从上方表格中选择要修改或删除的记录ID"
            )
            
            # 检查记录是否存在
            if selected_id in df["record_id"].values:
                # 获取选中的记录
                selected_record = df[df["record_id"] == selected_id].iloc[0]
                
                # 操作按钮
                col_edit, col_delete = st.columns(2)
                
                with col_edit:
                    if st.button("✏️ 编辑记录"):
                        # 填充表单进行编辑
                        st.session_state["edit_record_id"] = selected_id
                        st.session_state["edit_mode"] = True
                
                with col_delete:
                    # 使用会话状态跟踪删除确认
                    if "delete_confirm" not in st.session_state:
                        st.session_state["delete_confirm"] = False
                    
                    if st.button("🗑️ 删除记录"):
                        st.session_state["delete_confirm"] = True
                    
                    if st.session_state["delete_confirm"]:
                        if st.checkbox("确认删除此记录？此操作不可撤销！"):
                            if st.button("⚠️ 确认删除"):
                                df = df[df["record_id"] != selected_id]
                                # 重新编号剩余记录的ID，保持连续
                                df = df.sort_values("record_id").reset_index(drop=True)
                                df["record_id"] = df.index + 1
                                save_data(df)
                                st.success("✅ 记录已删除！")
                                st.session_state["delete_confirm"] = False
                                st.rerun()
                        else:
                            if st.button("❌ 取消删除"):
                                st.session_state["delete_confirm"] = False
                
                # 编辑表单
                if st.session_state.get("edit_mode") and st.session_state.get("edit_record_id") == selected_id:
                    st.markdown("---")
                    st.subheader("编辑训练记录")
                    
                    with st.form("edit_record_form"):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # 处理日期字段的nan值
                            date_value = pd.to_datetime(selected_record["train_date"]).date() if pd.notna(selected_record["train_date"]) else datetime.now().date()
                            train_date = st.date_input(
                                "📅 训练日期",
                                value=date_value,
                                help="选择训练日期"
                            )
                            
                            # 处理动作名称字段的nan值
                            action_value = selected_record["action_name"] if pd.notna(selected_record["action_name"]) else "深蹲"
                            action_name = st.selectbox(
                                "🏋️ 训练动作",
                                options=["深蹲", "俯卧撑", "平板支撑", "弓步", "开合跳", "其他"],
                                index=["深蹲", "俯卧撑", "平板支撑", "弓步", "开合跳", "其他"].index(action_value) if action_value in ["深蹲", "俯卧撑", "平板支撑", "弓步", "开合跳", "其他"] else 0,
                                help="选择训练的动作类型"
                            )
                            
                            # 处理训练时长字段的nan值和小于1的值
                            duration_value = max(1, int(selected_record["train_duration"])) if pd.notna(selected_record["train_duration"]) else 30
                            train_duration = st.number_input(
                                "⏱️ 训练时长（分钟）",
                                min_value=1,
                                max_value=180,
                                value=duration_value,
                                step=5,
                                help="输入训练时长"
                            )
                        
                        with col2:
                            # 处理评分字段的nan值
                            score_value = int(selected_record["action_score"]) if pd.notna(selected_record["action_score"]) else 80
                            action_score = st.slider(
                                "⭐ 姿态标准分（0-100）",
                                min_value=0,
                                max_value=100,
                                value=score_value,
                                step=5,
                                help="根据动作标准程度打分"
                            )
                            
                            # 处理动作次数字段的nan值
                            times_value = int(selected_record["train_times"]) if pd.notna(selected_record["train_times"]) else 20
                            train_times = st.number_input(
                                "🔢 动作完成次数",
                                min_value=0,
                                max_value=1000,
                                value=times_value,
                                step=5,
                                help="完成的动作次数"
                            )
                            
                            # 处理身体感受字段的nan值
                            feel_value = selected_record["feel"] if pd.notna(selected_record["feel"]) else "良好"
                            feel = st.selectbox(
                                "😊 身体感受",
                                options=["优秀", "良好", "一般", "较差", "休息"],
                                index=["优秀", "良好", "一般", "较差", "休息"].index(feel_value) if feel_value in ["优秀", "良好", "一般", "较差", "休息"] else 1,
                                help="训练后的身体感受"
                            )
                        
                        remark = st.text_area(
                            "📝 备注",
                            value=selected_record["remark"],
                            placeholder="可以记录训练细节、注意事项等...",
                            help="可选的备注信息"
                        )
                        
                        col_save, col_cancel = st.columns(2)
                        with col_save:
                            if st.form_submit_button("✅ 保存修改"):
                                # 验证数据
                                if pd.isna(train_date) or pd.isna(action_name) or pd.isna(train_duration):
                                    st.error("❌ 请填写所有必填字段！")
                                else:
                                    # 更新记录
                                    df.loc[df["record_id"] == selected_id, [
                                        "train_date", "action_name", "train_duration",
                                        "action_score", "train_times", "feel", "remark"
                                    ]] = [
                                        train_date.strftime("%Y-%m-%d"),
                                        action_name,
                                        int(train_duration),
                                        int(action_score),
                                        int(train_times),
                                        feel,
                                        remark if remark else ""
                                    ]
                                    save_data(df)
                                    st.success("✅ 记录已更新！")
                                    st.session_state["edit_mode"] = False
                                    st.session_state["edit_record_id"] = None
                                    # 刷新页面
                                    st.session_state["data_updated"] = True
                                    st.rerun()
                        
                        with col_cancel:
                            if st.form_submit_button("❌ 取消"):
                                st.session_state["edit_mode"] = False
                                st.session_state["edit_record_id"] = None
            else:
                st.warning(f"未找到ID为 {selected_id} 的记录")

    # ============================================================
    # 标签页4：统计可视化
    # ============================================================
    with tab4:
        st.header("📈 训练数据可视化")
        st.markdown("---")
        
        if df.empty:
            st.warning("暂无数据可可视化，请先添加训练记录！")
        else:
            # 设置matplotlib中文字体（通过环境变量）
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # 设置中文字体（使用英文避免字体问题）
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 创建图表
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 动作类型分布")
                fig, ax = plt.subplots(figsize=(6, 4))
                
                action_counts = df["action_name"].value_counts()
                colors = plt.cm.Set3(range(len(action_counts)))
                ax.pie(
                    action_counts.values,
                    labels=action_counts.index,
                    autopct='%1.1f%%',
                    colors=colors,
                    startangle=90
                )
                ax.set_title('Action Type Distribution', fontsize=12)
                st.pyplot(fig)
            
            with col2:
                st.subheader("⭐ 评分分布")
                fig, ax = plt.subplots(figsize=(6, 4))
                
                bins = range(0, 101, 10)
                ax.hist(df["action_score"], bins=bins, color='skyblue', edgecolor='white', alpha=0.8)
                ax.set_xlabel('Score')
                ax.set_ylabel('Count')
                ax.set_title('Score Distribution', fontsize=12)
                ax.set_xticks(bins)
                st.pyplot(fig)
            
            # 第二行图表
            col3, col4 = st.columns(2)
            
            with col3:
                st.subheader("📅 训练趋势")
                fig, ax = plt.subplots(figsize=(8, 4))
                
                # 确保action_score是数值类型
                df_copy = df.copy()
                df_copy["action_score"] = pd.to_numeric(df_copy["action_score"], errors='coerce')
                df_copy = df_copy.dropna(subset=["action_score"])
                
                df_copy["train_date"] = pd.to_datetime(df_copy["train_date"])
                daily_score = df_copy.groupby("train_date")["action_score"].mean()
                
                if not daily_score.empty:
                    ax.plot(daily_score.index, daily_score.values, marker='o', linewidth=2, color='#2E86AB')
                    ax.fill_between(daily_score.index, daily_score.values, alpha=0.3, color='#2E86AB')
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Average Score')
                    ax.set_title('Daily Training Score Trend', fontsize=12)
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                else:
                    ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
                
                st.pyplot(fig)
            
            with col4:
                st.subheader("😊 身体感受分布")
                fig, ax = plt.subplots(figsize=(6, 4))
                
                feel_counts = df["feel"].value_counts()
                colors = ['#2ecc71', '#f1c40f', '#e74c3c', '#3498db', '#9b59b6']
                ax.bar(feel_counts.index, feel_counts.values, color=colors[:len(feel_counts)])
                ax.set_xlabel('Feeling')
                ax.set_ylabel('Count')
                ax.set_title('Body Feeling Distribution', fontsize=12)
                st.pyplot(fig)
            
            # 第三行：详细统计
            st.markdown("---")
            st.subheader("📈 详细统计信息")
            
            # 显示关键指标
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            
            with col_m1:
                total_trainings = df["train_date"].nunique()
                st.metric("🏋️ 总训练天数", f"{total_trainings}天")
            
            with col_m2:
                total_duration = df["train_duration"].sum()
                st.metric("⏱️ 总训练时长", f"{total_duration}分钟")
            
            with col_m3:
                total_reps = df["train_times"].sum()
                st.metric("🔢 总动作次数", f"{total_reps}次")
            
            with col_m4:
                avg_score = df["action_score"].mean()
                st.metric("⭐ 平均评分", f"{avg_score:.1f}分")
            
            # 按动作类型的详细统计
            st.markdown("---")
            st.subheader("📋 各动作类型详细统计")
            
            action_stats = df.groupby("action_name").agg({
                "train_duration": ["count", "mean", "sum"],
                "action_score": ["mean", "std"],
                "train_times": "sum"
            }).round(2)
            
            action_stats.columns = ["次数", "平均时长", "总时长", "平均评分", "评分标准差", "总次数"]
            st.dataframe(action_stats, use_container_width=True)
    
    # ============================================================
    # 标签页5：AI报告生成
    # ============================================================
    with tab5:
        st.header("🤖 AI训练报告生成")
        st.markdown("---")
        
        st.markdown("""
        ### 💡 功能说明
        
        本模块调用本地Ollama大模型，根据您的训练数据生成个性化的分析报告。
        
        **使用前提**：
        1. 安装Ollama：`curl -fsSL https://ollama.com/install.sh | sh`
        2. 启动服务：`ollama serve`
        3. 下载模型：`ollama pull qwen3.5:0.8b`
        
        **如果Ollama未启动，系统将自动生成模拟报告。**
        """)
        
        if df.empty:
            st.warning("暂无训练数据，请先添加记录后再生成报告！")
        else:
            # 显示当前数据概览
            st.subheader("📊 当前数据概览")
            
            col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
            
            with col_stat1:
                st.metric("总记录数", len(df))
            
            with col_stat2:
                st.metric("训练天数", df["train_date"].nunique())
            
            with col_stat3:
                st.metric("平均评分", f"{df['action_score'].mean():.1f}")
            
            with col_stat4:
                st.metric("总动作次数", df["train_times"].sum())
            
            st.markdown("---")
            
            # 生成报告按钮
            col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
            
            with col_btn2:
                generate_button = st.button(
                    "🤖 生成AI训练报告",
                    use_container_width=True,
                    type="primary"
                )
            
            # 报告显示区域
            report_container = st.container()
            
            if generate_button:
                with st.spinner("🤔 AI正在分析您的训练数据，请稍候..."):
                    try:
                        # 调用Ollama API生成报告
                        api = OllamaAPI()
                        report = api.generate_report(df)
                        
                        # 显示报告
                        with report_container:
                            st.markdown("---")
                            st.subheader("📄 训练分析报告")
                            st.markdown(report)
                            
                            # 下载报告按钮
                            st.download_button(
                                label="📥 下载报告",
                                data=report,
                                file_name=f"训练报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain"
                            )
                            
                    except Exception as e:
                        st.error(f"❌ 生成报告出错：{str(e)}")
                        st.info("请检查Ollama服务是否正常运行")
            
            else:
                st.info("👆 点击上方按钮生成AI训练报告")
    
    # ============================================================
    # 标签页6：数据导出
    # ============================================================
    with tab6:
        st.header("📥 数据导出")
        st.markdown("---")
        
        if df.empty:
            st.warning("暂无数据可导出！")
        else:
            # 显示导出选项
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📄 CSV文件导出")
                
                # 准备CSV数据
                csv_data = df.to_csv(index=False, encoding="utf-8-sig")
                
                # 下载按钮
                st.download_button(
                    label="⬇️ 下载CSV文件",
                    data=csv_data,
                    file_name=f"fitness_records_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                st.caption(f"文件包含 {len(df)} 条记录")
            
            with col2:
                st.subheader("📊 数据统计摘要")
                
                # 生成统计摘要
                summary = f"""
## 健身训练数据统计摘要

### 基本信息
- 总训练记录数：{len(df)}条
- 训练天数：{df['train_date'].nunique()}天
- 数据时间范围：{df['train_date'].min()} 至 {df['train_date'].max()}

### 训练时长
- 总训练时长：{df['train_duration'].sum()}分钟
- 平均训练时长：{df['train_duration'].mean():.1f}分钟/次
- 最长单次训练：{df['train_duration'].max()}分钟

### 动作质量
- 平均姿态评分：{df['action_score'].mean():.1f}分
- 最高评分：{df['action_score'].max()}分
- 最低评分：{df['action_score'].min()}分
- 评分标准差：{df['action_score'].std():.1f}

### 动作完成
- 总动作次数：{df['train_times'].sum()}次
- 单次最多：{df['train_times'].max()}次

### 动作类型分布
"""
                
                for action, count in df['action_name'].value_counts().items():
                    pct = count / len(df) * 100
                    summary += f"- {action}：{count}次 ({pct:.1f}%)\n"
                
                summary += f"""
### 身体感受分布
"""
                
                for feel, count in df['feel'].value_counts().items():
                    pct = count / len(df) * 100
                    summary += f"- {feel}：{count}次 ({pct:.1f}%)\n"
                
                summary += f"""
---
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
                
                # 下载摘要按钮
                st.download_button(
                    label="⬇️ 下载统计摘要",
                    data=summary,
                    file_name=f"训练统计摘要_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            # 数据预览
            st.markdown("---")
            st.subheader("👁️ 数据预览")
            
            st.dataframe(
                df.head(10),
                use_container_width=True,
                hide_index=True
            )
            
            if len(df) > 10:
                st.caption(f"显示前10条记录，共 {len(df)} 条")
    
    # ============================================================
    # 页脚
    # ============================================================
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; padding: 1rem;">
            <p>💪 健身姿态检测 + AI训练报告系统 | 基于 MediaPipe + Ollama</p>
            <p style="font-size: 0.8rem;">
                技术栈：MediaPipe姿态估计 | Pandas数据管理 | Streamlit交互界面 | Ollama本地大模型
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 摄像头实时检测辅助函数
# ============================================================

def get_detector():
    """获取全局检测器实例"""
    global shared_detector
    with detector_lock:
        if shared_detector is None:
            shared_detector = PoseDetector(static_image_mode=False)
        return shared_detector


def process_frame(frame, action_name):
    """处理单帧图像，返回标注后的图像和分析结果"""
    import time
    
    detector = get_detector()
    
    # 获取当前时间戳（毫秒）
    timestamp_ms = int(time.time() * 1000)
    
    # 检测姿态
    success, landmarks, annotated_image = detector.detect(frame, timestamp_ms)
    
    analysis = None
    if success and landmarks:
        motion_type = None if action_name == "自动检测" else action_name
        analysis = detector.analyze_motion(landmarks, motion_type)
    else:
        # 如果没有检测到人体，返回原始帧
        annotated_image = frame.copy()
    
    return annotated_image, analysis





# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":
    main()
