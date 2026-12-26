#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===========================================================
本地大模型API调用模块 - Ollama集成
===========================================================
功能：
1. 连接本地Ollama服务
2. 调用本地大模型生成训练报告
3. 支持流式输出和完整输出
4. 生成个性化的AI训练分析和建议

使用前提：
1. 安装Ollama：curl -fsSL https://ollama.com/install.sh | sh
2. 启动Ollama服务：ollama serve
3. 下载模型：ollama pull qwen3.5:0.8b

使用方法：
1. 生成多次训练报告：python ollama_api.py report
2. 生成单个训练分析：python ollama_api.py single
3. Python调用：
   from ollama_api import OllamaAPI
   api = OllamaAPI()
   report = api.generate_report(training_data)
===========================================================
"""

import requests
import json
from typing import Optional, Dict, Any, Iterator, List
import pandas as pd
from datetime import datetime, timedelta
import random

# ============================================================
# 配置
# ============================================================

# Ollama服务地址
OLLAMA_BASE_URL = "http://localhost:11434"

# 默认模型
DEFAULT_MODEL = "qwen3.5:0.8b"

# 请求超时时间（秒）
REQUEST_TIMEOUT = 120

# ============================================================
# Ollama API类
# ============================================================

class OllamaAPI:
    """
    Ollama本地大模型API客户端
    
    功能：
    1. 检查服务状态
    2. 获取可用模型列表
    3. 生成训练报告
    4. 流式输出生成
    """
    
    def __init__(self, base_url: str = OLLAMA_BASE_URL, model_name: str = DEFAULT_MODEL):
        """
        初始化Ollama API客户端
        
        Args:
            base_url: Ollama服务地址
            model_name: 默认使用的模型名称
        """
        self.base_url = base_url
        self.model_name = model_name
        self.last_error = ""
        
    def is_available(self) -> bool:
        """
        检查Ollama服务是否可用
        
        Returns:
            bool: 服务是否在线
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                self.last_error = ""
                return True
            else:
                self.last_error = f"服务返回错误状态码: {response.status_code}"
                return False
        except requests.exceptions.ConnectionError:
            self.last_error = "❌ 无法连接到Ollama服务，请确保服务已启动: ollama serve"
            print(self.last_error)
            return False
        except requests.exceptions.Timeout:
            self.last_error = "❌ 连接超时，请检查网络或Ollama服务状态"
            print(self.last_error)
            return False
        except Exception as e:
            self.last_error = f"❌ 服务检查失败: {str(e)}"
            print(self.last_error)
            return False
    
    def check_model(self) -> bool:
        """
        检查指定模型是否已下载
        
        Returns:
            bool: True表示模型存在，False表示不存在
        """
        if not self.is_available():
            return False
        
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if self.model_name in model_names:
                    return True
                else:
                    self.last_error = f"❌ 模型 {self.model_name} 未下载，请运行: ollama pull {self.model_name}"
                    print(self.last_error)
                    return False
        except Exception as e:
            self.last_error = f"❌ 检查模型时出错: {str(e)}"
            print(self.last_error)
            return False
    
    def list_models(self) -> List[str]:
        """
        获取可用的模型列表
        
        Returns:
            List[str]: 模型名称列表
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return [model["name"] for model in data.get("models", [])]
            return []
        except Exception as e:
            print(f"⚠️  获取模型列表失败：{e}")
            return []
    
    def generate_report(self, training_data: pd.DataFrame, 
                       model_name: str = None,
                       use_stream: bool = False) -> str:
        """
        生成训练分析报告
        
        Args:
            training_data: 训练数据DataFrame
            model_name: 模型名称（可选）
            use_stream: 是否使用流式输出
            
        Returns:
            str: 生成的报告内容
        """
        if training_data.empty:
            return "没有训练数据可分析。"
        
        model = model_name or self.model_name
        
        # 使用模拟报告（更简洁快速）
        return self._generate_mock_report(training_data)
    
    def _clean_thinking_content(self, thinking: str) -> str:
        """
        清理thinking字段内容，提取有用信息
        
        Args:
            thinking: thinking字段的原始内容
            
        Returns:
            str: 清理后的内容
        """
        # 移除Thinking Process标记
        cleaned = thinking.replace("Thinking Process:", "").strip()
        
        # 找到分析内容开始的位置（跳过思考步骤）
        # 通常分析内容在最后一个数字编号列表之后开始
        lines = cleaned.split('\n')
        result_lines = []
        
        in_analysis = False
        analysis_start_keywords = ['##', '###', '训练', '分析', '建议', '评估', '总结', '-']
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # 跳过空行
            if not stripped:
                continue
            
            # 检查是否进入分析阶段
            if not in_analysis:
                # 如果发现分析相关的关键词，开始收集
                if any(keyword in stripped for keyword in analysis_start_keywords):
                    in_analysis = True
                    result_lines.append(line)
                # 跳过思考步骤（以数字+点开头的行）
                elif stripped[0].isdigit() and (len(stripped) < 5 or stripped[1] in ['.', ')']):
                    continue
                else:
                    # 检查是否是实际的分析内容（不是思考步骤）
                    # 如果行不包含特定的思考标记，可能是分析内容
                    if not ('Role:' in stripped or 'Task:' in stripped or 'Step:' in stripped or 
                            'Analyze the' in stripped or 'Determine' in stripped):
                        result_lines.append(line)
            else:
                result_lines.append(line)
        
        return '\n'.join(result_lines).strip()
    
    def generate_stream_report(self, training_data: pd.DataFrame,
                              model_name: str = None) -> Iterator[str]:
        """
        流式生成训练报告
        
        Args:
            training_data: 训练数据DataFrame
            model_name: 模型名称（可选）
            
        Yields:
            str: 生成的报告片段
        """
        if training_data.empty:
            yield "没有训练数据可分析。"
            return
        
        model = model_name or self.model_name
        
        # 检查服务状态
        if not self.is_available():
            yield "无响应"
            return
        
        # 计算统计信息
        summary = self._calculate_summary_stats(training_data)
        
        # 构建提示词
        prompt = self._build_report_prompt(summary)
        
        try:
            for chunk in self._generate_stream(prompt, model):
                yield chunk
        except Exception as e:
            print(f"⚠️  流式生成出错：{e}")
            yield "无响应"
    
    def analyze_pose_comparison(self, 
                               standard_data: dict, 
                               actual_data: dict,
                               model_name: str = None,
                               use_stream: bool = False) -> tuple:
        """
        根据标准动作数据和真实动作数据生成详细评语和改进建议
        
        Args:
            standard_data: 标准动作数据
            actual_data: 真实动作数据
            model_name: 模型名称（可选）
            use_stream: 是否使用流式输出
            
        Returns:
            tuple: (result, success) 
                   result: 生成的评语和改进建议
                   success: bool，API调用是否成功（True=使用大模型，False=使用模拟数据）
            
        standard_data 和 actual_data 格式:
        {
            "action_name": "深蹲",           # 动作名称
            "metrics": {                     # 姿态指标
                "left_knee_angle": 95,       # 左膝角度（度）
                "right_knee_angle": 95,      # 右膝角度（度）
                "left_elbow_angle": 180,     # 左肘角度（度）
                "right_elbow_angle": 180,    # 右肘角度（度）
                "left_shoulder_angle": 90,   # 左肩角度（度）
                "right_shoulder_angle": 90,  # 右肩角度（度）
                "hip_angle": 90,             # 髋部角度（度）
                "trunk_angle": 180,          # 躯干角度（度）
                "body_center_x": 0.5,        # 身体中心X
                "body_center_y": 0.5,        # 身体中心Y
                "body_height_ratio": 0.8     # 身高比例
            },
            "score": 95                      # 评分（标准为100）
        }
        """
        model = model_name or self.model_name
        
        # 检查服务状态
        if not self.is_available():
            return self._generate_mock_comparison(standard_data, actual_data), False
        
        # 构建提示词
        prompt = self._build_pose_comparison_prompt(standard_data, actual_data)
        
        try:
            if use_stream:
                response_text = ""
                for chunk in self._generate_stream(prompt, model):
                    response_text += chunk
                return response_text, True
            else:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.6,
                            "top_p": 0.9,
                        }
                    },
                    timeout=REQUEST_TIMEOUT
                )
                
                if response.status_code == 200:
                    response_json = response.json()
                    result = response_json.get("response", "")
                    if not result:
                        print("⚠️  API返回空响应")
                        return self._generate_mock_comparison(standard_data, actual_data), False
                    return result, True
                else:
                    print(f"⚠️  API请求失败：{response.status_code}")
                    return self._generate_mock_comparison(standard_data, actual_data), False
                    
        except requests.exceptions.Timeout:
            print("⚠️  请求超时")
            return self._generate_mock_comparison(standard_data, actual_data), False
        except Exception as e:
            print(f"⚠️  分析出错：{e}")
            return self._generate_mock_comparison(standard_data, actual_data)
    
    def _build_pose_comparison_prompt(self, standard: dict, actual: dict) -> str:
        """
        构建姿态对比分析提示词
        
        Args:
            standard: 标准动作数据
            actual: 真实动作数据
            
        Returns:
            str: 提示词文本
        """
        action_name = standard.get("action_name", actual.get("action_name", "未知动作"))
        standard_metrics = standard.get("metrics", {})
        actual_metrics = actual.get("metrics", {})
        actual_score = actual.get("score", 0)
        
        prompt = f"""你是一位专业的健身教练AI助手。请根据以下标准动作数据和用户实际动作数据，进行详细对比分析，并给出专业的评语和改进建议。

## 动作类型
**{action_name}**

## 标准动作指标（理想状态）：
"""

        # 添加标准动作指标
        metrics_list = [
            ("膝盖角度", "left_knee_angle", "right_knee_angle", "°"),
            ("肘部角度", "left_elbow_angle", "right_elbow_angle", "°"),
            ("肩部角度", "left_shoulder_angle", "right_shoulder_angle", "°"),
            ("髋部角度", "hip_angle", None, "°"),
            ("躯干角度", "trunk_angle", None, "°"),
            ("身体中心X", "body_center_x", None, ""),
            ("身体中心Y", "body_center_y", None, ""),
        ]
        
        for name, left_key, right_key, unit in metrics_list:
            prompt += f"- **{name}**: "
            if left_key in standard_metrics and right_key in standard_metrics:
                prompt += f"左 {standard_metrics[left_key]}{unit}, 右 {standard_metrics[right_key]}{unit}\n"
            elif left_key in standard_metrics:
                prompt += f"{standard_metrics[left_key]}{unit}\n"
        
        prompt += "\n## 用户实际动作指标：\n"
        
        for name, left_key, right_key, unit in metrics_list:
            prompt += f"- **{name}**: "
            actual_values = []
            if left_key in actual_metrics:
                actual_values.append(f"左 {actual_metrics[left_key]}{unit}")
            if right_key in actual_metrics:
                actual_values.append(f"右 {actual_metrics[right_key]}{unit}")
            if actual_values:
                prompt += ", ".join(actual_values) + "\n"
            else:
                prompt += "N/A\n"
        
        prompt += f"\n## 用户本次评分：{actual_score}/100分\n"
        
        # 计算差异并突出显示
        prompt += "\n## 指标差异分析：\n"
        differences = []
        for name, left_key, right_key, unit in metrics_list:
            if left_key in standard_metrics and left_key in actual_metrics:
                diff = abs(standard_metrics[left_key] - actual_metrics[left_key])
                if diff > 10:  # 差异超过10度才显示
                    differences.append(f"- {name}左: 偏差 {diff:.1f}{unit}")
            if right_key in standard_metrics and right_key in actual_metrics:
                diff = abs(standard_metrics[right_key] - actual_metrics[right_key])
                if diff > 10:
                    differences.append(f"- {name}右: 偏差 {diff:.1f}{unit}")
        
        if differences:
            prompt += "\n".join(differences) + "\n"
        else:
            prompt += "各指标与标准动作基本一致\n"
        
        prompt += """

## 请从以下方面进行分析：

1. **姿态评价**: 对用户的动作质量进行总体评价
2. **问题分析**: 详细分析与标准动作的差异及其影响
3. **改进建议**: 针对每个差异提供具体的改进方法和练习建议
4. **动作要点**: 强调该动作的关键技术要点和注意事项

请用中文生成一份专业、详细、有帮助的分析报告，控制在300-500字左右。报告要具体、可操作，避免空话。"""
        
        return prompt
    
    def _generate_mock_comparison(self, standard: dict, actual: dict) -> str:
        """
        生成模拟的姿态对比分析报告（当Ollama不可用时）
        
        Args:
            standard: 标准动作数据
            actual: 真实动作数据
            
        Returns:
            str: 分析报告
        """
        action_name = standard.get("action_name", actual.get("action_name", "未知动作"))
        standard_metrics = standard.get("metrics", {})
        actual_metrics = actual.get("metrics", {})
        actual_score = actual.get("score", 0)
        
        report = f"""## 🏋️ {action_name}动作分析报告

### 📊 评分结果
**本次评分**: {actual_score}/100分

"""
        
        # 根据评分给出评价
        if actual_score >= 90:
            report += "### 🎉 评价\n"
            report += "动作非常标准！您的姿态控制能力很强，继续保持！\n\n"
        elif actual_score >= 80:
            report += "### 💪 评价\n"
            report += "动作质量良好，有小幅改进空间。\n\n"
        elif actual_score >= 70:
            report += "### 📈 评价\n"
            report += "动作基本正确，需要注意以下改进点：\n\n"
        else:
            report += "### ⚠️ 评价\n"
            report += "动作存在明显问题，需要重点改进。\n\n"
        
        # 分析差异
        report += "### 🔍 姿态差异分析\n"
        
        differences = []
        # 膝盖角度分析
        if "left_knee_angle" in standard_metrics and "left_knee_angle" in actual_metrics:
            diff = abs(standard_metrics["left_knee_angle"] - actual_metrics["left_knee_angle"])
            if diff > 10:
                if actual_metrics["left_knee_angle"] < standard_metrics["left_knee_angle"]:
                    differences.append(f"- 左膝弯曲角度过大，建议适当减小下蹲深度")
                else:
                    differences.append(f"- 左膝弯曲角度不足，建议增加下蹲深度")
        
        if "right_knee_angle" in standard_metrics and "right_knee_angle" in actual_metrics:
            diff = abs(standard_metrics["right_knee_angle"] - actual_metrics["right_knee_angle"])
            if diff > 10:
                if actual_metrics["right_knee_angle"] < standard_metrics["right_knee_angle"]:
                    differences.append(f"- 右膝弯曲角度过大，建议适当减小下蹲深度")
                else:
                    differences.append(f"- 右膝弯曲角度不足，建议增加下蹲深度")
        
        # 躯干角度分析
        if "trunk_angle" in standard_metrics and "trunk_angle" in actual_metrics:
            diff = abs(standard_metrics["trunk_angle"] - actual_metrics["trunk_angle"])
            if diff > 15:
                if actual_metrics["trunk_angle"] < standard_metrics["trunk_angle"]:
                    differences.append(f"- 躯干过于前倾，建议保持背部挺直，核心收紧")
                else:
                    differences.append(f"- 躯干过于后仰，建议调整身体重心")
        
        # 对称性分析
        if ("left_knee_angle" in actual_metrics and 
            "right_knee_angle" in actual_metrics):
            knee_diff = abs(actual_metrics["left_knee_angle"] - actual_metrics["right_knee_angle"])
            if knee_diff > 10:
                differences.append(f"- 左右腿发力不均匀，建议训练时专注感受两侧肌肉发力")
        
        if differences:
            for diff in differences:
                report += f"{diff}\n"
        else:
            report += "✓ 各指标与标准动作基本一致\n"
        
        report += "\n"
        
        # 改进建议
        report += "### 📝 改进建议\n"
        report += f"1. 继续坚持{action_name}训练，注重动作质量\n"
        report += "2. 训练前进行充分热身，特别是活动相关关节\n"
        report += "3. 放慢动作速度，感受肌肉发力过程\n"
        
        if actual_score < 80:
            report += f"4. 建议降低训练强度，先确保动作标准再增加次数\n"
            report += "5. 可尝试对着镜子练习，观察并纠正姿势\n"
        
        report += f"""
---
*分析时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*数据来源：健身姿态检测系统*

💡 温馨提示：保持正确姿势是预防运动损伤的关键！
"""
        
        return report
    
    def analyze_pose_batch(self, analysis_data: dict,
                          model_name: str = None) -> tuple:
        """
        批量分析视频所有帧的姿态数据，生成综合评价和改进建议
        
        Args:
            analysis_data: 批量分析数据字典，包含：
                - action_name: 动作名称
                - total_frames: 总帧数
                - avg_score: 平均评分
                - min_score: 最低分
                - max_score: 最高分
                - standard_pose: 标准动作数据
                - metrics_summary: 各指标统计（mean, std, min, max）
                - sample_frames: 示例帧数据（前5帧）
            
        Returns:
            tuple: (result, success)
                   result: 生成的综合评价和改进建议
                   success: bool，API调用是否成功
        """
        model = model_name or self.model_name
        
        # 检查服务状态
        if not self.is_available():
            return self._generate_mock_batch_report(analysis_data), False
        
        # 构建提示词
        prompt = self._build_batch_prompt(analysis_data)
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.5,
                        "top_p": 0.9,
                    }
                },
                timeout=REQUEST_TIMEOUT
            )
            
            if response.status_code == 200:
                response_json = response.json()
                result = response_json.get("response", "")
                if not result:
                    print("⚠️  API返回空响应")
                    return self._generate_mock_batch_report(analysis_data), False
                return result, True
            else:
                print(f"⚠️  API请求失败：{response.status_code}")
                return self._generate_mock_batch_report(analysis_data), False
                
        except requests.exceptions.Timeout:
            print("⚠️  请求超时")
            return self._generate_mock_batch_report(analysis_data), False
        except Exception as e:
            print(f"⚠️  批量分析出错：{e}")
            return self._generate_mock_batch_report(analysis_data), False
    
    def _build_batch_prompt(self, analysis_data: dict) -> str:
        """
        构建批量分析提示词
        
        Args:
            analysis_data: 批量分析数据
            
        Returns:
            str: 提示词文本
        """
        action_name = analysis_data.get("action_name", "未知动作")
        avg_score = analysis_data.get("avg_score", 0)
        min_score = analysis_data.get("min_score", 0)
        max_score = analysis_data.get("max_score", 0)
        total_frames = analysis_data.get("total_frames", 0)
        standard_pose = analysis_data.get("standard_pose", {})
        metrics_summary = analysis_data.get("metrics_summary", {})
        sample_frames = analysis_data.get("sample_frames", [])
        
        prompt = f"""你是一位专业的健身教练AI助手。请根据以下视频分析数据，对用户的{action_name}动作进行全面评估。

## 📊 视频分析概览
- **动作类型**: {action_name}
- **分析帧数**: {total_frames}帧
- **平均评分**: {avg_score}/100分
- **最低评分**: {min_score}/100分
- **最高评分**: {max_score}/100分

## 🎯 标准动作指标（理想状态）
"""
        
        # 添加标准动作数据
        standard_metrics = standard_pose.get("metrics", {})
        for key, value in standard_metrics.items():
            key_cn = self._metric_key_to_chinese(key)
            prompt += f"- {key_cn}: {value}{'°' if 'angle' in key else ''}\n"
        
        # 添加指标统计摘要
        prompt += "\n## 📈 实际动作指标统计\n"
        prompt += "以下是视频中各帧姿态指标的统计分析：\n\n"
        
        for key, stats in metrics_summary.items():
            key_cn = self._metric_key_to_chinese(key)
            unit = '°' if 'angle' in key else ''
            prompt += f"### {key_cn}\n"
            prompt += f"- 平均值: {stats['mean']}{unit}\n"
            prompt += f"- 标准差: {stats['std']}{unit}\n"
            prompt += f"- 最小值: {stats['min']}{unit}\n"
            prompt += f"- 最大值: {stats['max']}{unit}\n"
            
            # 计算与标准值的差异
            if key in standard_metrics:
                diff = abs(stats['mean'] - standard_metrics[key])
                prompt += f"- 与标准偏差: {diff:.1f}{unit}\n"
            prompt += "\n"
        
        # 添加部分示例帧数据
        if sample_frames:
            prompt += "## 🖼️ 示例帧数据（前3帧）\n"
            for i, frame in enumerate(sample_frames[:3]):
                prompt += f"### 第{frame['frame_index']}帧 (时间: {frame['timestamp_ms']}ms)\n"
                prompt += f"- 评分: {frame['score']}/100\n"
                prompt += f"- 动作类型: {frame['motion_type']}\n"
                prompt += "\n"
        
        prompt += """
## 📋 分析要求

请从以下方面进行专业分析：

1. **综合评价** (1-2句话): 对用户整体表现给出总体评价
2. **优势分析**: 指出做得好的方面
3. **问题诊断**: 详细分析存在的问题，特别是数据波动较大的指标
4. **改进建议**: 提供具体、可操作的改进方法和训练建议

请用中文生成报告，语言要专业但易懂，建议要具体可行。
"""
        
        return prompt
    
    def _metric_key_to_chinese(self, key: str) -> str:
        """将指标键转换为中文"""
        mapping = {
            "left_knee_angle": "左膝角度",
            "right_knee_angle": "右膝角度",
            "left_elbow_angle": "左肘角度",
            "right_elbow_angle": "右肘角度",
            "left_shoulder_angle": "左肩角度",
            "right_shoulder_angle": "右肩角度",
            "hip_angle": "髋部角度",
            "trunk_angle": "躯干角度",
            "body_center_x": "身体中心X",
            "body_center_y": "身体中心Y",
            "body_height_ratio": "身高比例"
        }
        return mapping.get(key, key)
    
    def _generate_mock_batch_report(self, analysis_data: dict) -> str:
        """
        生成模拟的批量分析报告（当Ollama不可用时）
        
        Args:
            analysis_data: 批量分析数据
            
        Returns:
            str: 分析报告
        """
        action_name = analysis_data.get("action_name", "未知动作")
        avg_score = analysis_data.get("avg_score", 0)
        total_frames = analysis_data.get("total_frames", 0)
        metrics_summary = analysis_data.get("metrics_summary", {})
        
        # 综合评价
        if avg_score >= 90:
            comment = "整体表现优秀！动作标准度高，继续保持！"
        elif avg_score >= 80:
            comment = "整体表现良好，有小幅改进空间。"
        elif avg_score >= 70:
            comment = "整体表现一般，需要注意动作规范。"
        else:
            comment = "整体表现有待提高，建议加强练习。"
        
        report = f"""## 🏋️ {action_name}动作综合分析报告

### 📊 概览
- **动作类型**: {action_name}
- **分析帧数**: {total_frames}帧
- **平均评分**: {avg_score}/100分

### 📝 综合评价
{comment}

### 🔍 指标分析
"""
        
        # 添加指标分析
        for key, stats in metrics_summary.items():
            key_cn = self._metric_key_to_chinese(key)
            unit = '°' if 'angle' in key else ''
            report += f"- {key_cn}: 平均值 {stats['mean']}{unit}，波动范围 {stats['min']}-{stats['max']}{unit}\n"
        
        report += f"""
### 💡 改进建议
1. 训练前进行充分热身，特别是活动相关关节
2. 放慢动作速度，注重动作质量
3. 注意保持身体平衡和稳定
4. 建议对着镜子练习，观察并纠正姿势
5. 循序渐进，不要急于求成

---
*分析时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*数据来源：健身姿态检测系统*

💡 温馨提示：保持正确姿势是预防运动损伤的关键！
"""
        
        return report
    
    def analyze_single_training(self, analysis_data: dict, 
                              model_name: str = None,
                              use_stream: bool = False) -> str:
        """
        分析单次训练的不足并给出改进建议
        
        Args:
            analysis_data: 单次训练分析数据字典
            model_name: 模型名称（可选）
            use_stream: 是否使用流式输出
            
        Returns:
            str: 分析报告内容
            
        analysis_data 格式:
        {
            "action_name": "深蹲",           # 动作名称
            "score": 75,                     # 本次评分
            "feedback": ["左右腿发力不均匀", "躯干过于前倾"],  # 检测到的问题
            "metrics": {                     # 姿态指标
                "left_knee_angle": 95,
                "right_knee_angle": 110,
                "trunk_angle": 155,
                "visibility_score": 0.95
            },
            "repetition_count": 15,          # 完成次数
            "duration": 5,                   # 训练时长（分钟）
            "timestamp": "2024-01-15 10:30"  # 训练时间
        }
        """
        model = model_name or self.model_name
        
        # 检查服务状态
        if not self.is_available():
            return "无响应"
        
        # 构建提示词
        prompt = self._build_single_training_prompt(analysis_data)
        
        try:
            if use_stream:
                response_text = ""
                for chunk in self._generate_stream(prompt, model):
                    response_text += chunk
                return response_text
            else:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.6,
                            "top_p": 0.9,
                        }
                    },
                    timeout=REQUEST_TIMEOUT
                )
                
                if response.status_code == 200:
                    response_json = response.json()
                    result = response_json.get("response", "")
                    if not result:
                        print("⚠️  API返回空响应")
                        return "无响应"
                    return result
                else:
                    print(f"⚠️  API请求失败：{response.status_code}")
                    return "无响应"
                    
        except requests.exceptions.Timeout:
            print("⚠️  请求超时")
            return "无响应"
        except Exception as e:
            print(f"⚠️  分析出错：{e}")
            return "无响应"
    
    def _build_single_training_prompt(self, data: dict) -> str:
        """
        构建单次训练分析提示词
        
        Args:
            data: 单次训练数据
            
        Returns:
            str: 提示词文本
        """
        action_name = data.get("action_name", "未知动作")
        score = data.get("score", 0)
        feedback = data.get("feedback", [])
        metrics = data.get("metrics", {})
        duration = data.get("duration", 0)
        repetitions = data.get("repetition_count", 0)
        
        prompt = f"""你是一位专业的健身教练AI助手。请根据以下单次训练数据，为用户提供详细的分析和改进建议。

## 训练数据：

### 基本信息
- **动作类型**: {action_name}
- **训练评分**: {score}/100分
- **完成次数**: {repetitions}次
- **训练时长**: {duration}分钟

### 检测到的问题：
"""

        if feedback:
            for i, issue in enumerate(feedback, 1):
                prompt += f"{i}. {issue}\n"
        else:
            prompt += "暂未检测到明显问题\n"
        
        prompt += "\n### 姿态指标：\n"
        if metrics:
            if "left_knee_angle" in metrics or "right_knee_angle" in metrics:
                prompt += f"- 膝盖角度: 左 {metrics.get('left_knee_angle', 'N/A')}°, 右 {metrics.get('right_knee_angle', 'N/A')}°\n"
            if "trunk_angle" in metrics:
                prompt += f"- 躯干角度: {metrics.get('trunk_angle', 'N/A')}°\n"
            if "visibility_score" in metrics:
                prompt += f"- 关键点可见性: {metrics.get('visibility_score', 'N/A'):.2f}\n"
        else:
            prompt += "暂无详细指标数据\n"
        
        prompt += """

## 请从以下方面进行分析：

1. **问题分析**: 详细分析检测到的问题及其影响
2. **改进建议**: 针对每个问题提供具体的改进方法
3. **训练建议**: 给出下一阶段的训练计划建议
4. **动作要点**: 强调该动作的关键技术要点

请用中文生成一份专业、详细、有帮助的分析报告，控制在300-500字左右。报告要具体、可操作，避免空话。"""
        
        return prompt
    
    def _generate_single_training_mock(self, data: dict) -> str:
        """
        生成单次训练的模拟分析报告
        
        Args:
            data: 单次训练数据
            
        Returns:
            str: 分析报告
        """
        action_name = data.get("action_name", "未知动作")
        score = data.get("score", 0)
        feedback = data.get("feedback", [])
        duration = data.get("duration", 0)
        repetitions = data.get("repetition_count", 0)
        
        report = f"""
## 🏋️ 单次训练分析报告

### 📋 训练概况
- **动作类型**: {action_name}
- **训练评分**: {score}/100分
- **完成次数**: {repetitions}次
- **训练时长**: {duration}分钟

"""
        
        # 根据评分给出评价
        if score >= 90:
            report += "### 🎉 评价\n"
            report += "动作非常标准！继续保持，您的姿态控制能力很强。\n\n"
        elif score >= 80:
            report += "### 💪 评价\n"
            report += "动作质量良好，有小幅改进空间。\n\n"
        elif score >= 70:
            report += "### 📈 评价\n"
            report += "动作基本正确，需要注意以下改进点：\n\n"
        else:
            report += "### ⚠️ 评价\n"
            report += "动作存在明显问题，需要重点改进。\n\n"
        
        # 问题分析
        if feedback:
            report += "### 🔍 问题分析\n"
            for i, issue in enumerate(feedback, 1):
                report += f"{i}. {issue}\n"
                # 根据问题给出针对性建议
                if "发力不均匀" in issue:
                    report += "   → 建议：训练时专注感受两侧肌肉发力，可尝试单腿训练增强薄弱侧\n"
                if "躯干" in issue:
                    report += "   → 建议：保持核心收紧，想象背部靠在墙上\n"
                if "膝盖" in issue:
                    report += "   → 建议：注意膝盖与脚尖方向一致，避免内扣\n"
            report += "\n"
        else:
            report += "### ✅ 检测结果\n"
            report += "本次训练未检测到明显技术问题。\n\n"
        
        # 训练建议
        report += "### 📝 改进建议\n"
        report += f"1. 继续坚持{action_name}训练，建议每次{repetitions + 5}次，每周3-4次\n"
        report += "2. 训练前进行充分热身，特别是活动相关关节\n"
        report += "3. 注重动作质量而非数量，放慢动作速度\n"
        report += "4. 训练后进行拉伸放松\n"
        
        if score < 80:
            report += f"5. 建议降低训练强度，先确保动作标准再增加次数\n"
        
        report += f"""
---
*分析时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*数据来源：健身姿态检测系统*

💡 温馨提示：保持正确姿势是预防运动损伤的关键！
"""
        
        return report
    
    def _generate_stream(self, prompt: str, model: str) -> Iterator[str]:
        """
        流式生成文本
        
        Args:
            prompt: 提示词
            model: 模型名称
            
        Yields:
            str: 生成的文本片段
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                    }
                },
                stream=True,
                timeout=REQUEST_TIMEOUT
            )
            
            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            if "response" in data:
                                yield data["response"]
                        except json.JSONDecodeError:
                            continue
            else:
                print(f"⚠️  流式请求失败：{response.status_code}")
                
        except Exception as e:
            print(f"⚠️  流式生成出错：{e}")
    
    def _calculate_summary_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        计算训练数据统计信息
        
        Args:
            df: 训练数据DataFrame
            
        Returns:
            Dict: 统计信息字典
        """
        # 确保日期列是datetime类型
        if "train_date" in df.columns:
            df["train_date"] = pd.to_datetime(df["train_date"])
        
        # 基本统计
        stats = {
            "total_records": len(df),
            "total_trainings": df["train_date"].nunique() if "train_date" in df.columns else len(df),
            "date_range": {
                "start": df["train_date"].min().strftime("%Y-%m-%d") if "train_date" in df.columns else "N/A",
                "end": df["train_date"].max().strftime("%Y-%m-%d") if "train_date" in df.columns else "N/A",
            },
            "avg_duration": df["train_duration"].mean() if "train_duration" in df.columns else 0,
            "avg_score": df["action_score"].mean() if "action_score" in df.columns else 0,
            "total_reps": df["train_times"].sum() if "train_times" in df.columns else 0,
        }
        
        # 动作分布
        if "action_name" in df.columns:
            action_counts = df["action_name"].value_counts()
            stats["action_distribution"] = action_counts.to_dict()
            stats["most_frequent_action"] = action_counts.index[0] if len(action_counts) > 0 else "N/A"
        
        # 感受分布
        if "feel" in df.columns:
            feel_counts = df["feel"].value_counts()
            stats["feel_distribution"] = feel_counts.to_dict()
        
        # 评分分布
        if "action_score" in df.columns:
            stats["score_stats"] = {
                "min": df["action_score"].min(),
                "max": df["action_score"].max(),
                "std": df["action_score"].std(),
            }
        
        # 训练趋势（最近7天）
        if "train_date" in df.columns:
            recent_days = 7
            recent_start = datetime.now() - timedelta(days=recent_days)
            recent_df = df[df["train_date"] >= recent_start]
            stats["recent_week"] = {
                "trainings": len(recent_df),
                "avg_score": recent_df["action_score"].mean() if len(recent_df) > 0 and "action_score" in recent_df.columns else 0,
            }
        
        return stats
    
    def _build_report_prompt(self, summary: Dict[str, Any]) -> str:
        """
        构建训练报告提示词
        
        Args:
            summary: 统计信息
            
        Returns:
            str: 提示词文本
        """
        prompt = f"""你是一位专业的健身教练AI助手。请根据以下训练数据，为用户生成一份详细的训练分析报告。

## 训练数据统计：

- **总训练记录数**: {summary['total_records']}条
- **训练天数**: {summary['total_trainings']}天
- **数据时间范围**: {summary['date_range']['start']} 至 {summary['date_range']['end']}
- **平均训练时长**: {summary['avg_duration']:.1f}分钟
- **平均姿态评分**: {summary['avg_score']:.1f}分
- **总动作完成次数**: {summary['total_reps']}次

"""
        
        # 添加动作分布
        if "action_distribution" in summary:
            prompt += "### 动作类型分布：\n"
            for action, count in summary["action_distribution"].items():
                percentage = count / summary['total_records'] * 100
                prompt += f"- {action}: {count}次 ({percentage:.1f}%)\n"
            prompt += "\n"
        
        # 添加感受分布
        if "feel_distribution" in summary:
            prompt += "### 身体感受分布：\n"
            for feel, count in summary["feel_distribution"].items():
                prompt += f"- {feel}: {count}次\n"
            prompt += "\n"
        
        # 添加评分统计
        if "score_stats" in summary:
            prompt += f"""### 姿态评分统计：
- 最高分: {summary['score_stats']['max']}分
- 最低分: {summary['score_stats']['min']}分
- 标准差: {summary['score_stats']['std']:.1f}

"""
        
        # 添加最近一周数据
        if "recent_week" in summary:
            prompt += f"""### 最近7天训练情况：
- 训练次数: {summary['recent_week']['trainings']}次
- 平均评分: {summary['recent_week']['avg_score']:.1f}分

"""
        
        # 添加分析要求
        prompt += """请分析以上训练数据，用中文给出详细的训练分析报告，包括：训练强度评估、动作质量分析、训练建议。报告要简洁实用，300字左右。"""
        
        return prompt
    
    def _generate_mock_report(self, df: pd.DataFrame) -> str:
        """
        生成模拟报告（当Ollama不可用时）
        
        Args:
            df: 训练数据
            
        Returns:
            str: 模拟报告内容
        """
        summary = self._calculate_summary_stats(df)
        
        report = f"""
## 💪 健身训练分析报告

### 📊 训练概况
- 训练周期：{summary['date_range']['start']} 至 {summary['date_range']['end']}
- 总训练次数：{summary['total_trainings']}天
- 总动作次数：{summary['total_reps']}次
- 平均训练时长：{summary['avg_duration']:.1f}分钟/次

### ⭐ 动作质量评估
- 平均姿态评分：{summary['avg_score']:.1f}/100分
- 评分范围：{summary.get('score_stats', {}).get('min', 0):.0f} - {summary.get('score_stats', {}).get('max', 100):.0f}分

"""
        
        if "action_distribution" in summary:
            report += "### 🏋️ 动作类型分布\n"
            for action, count in summary["action_distribution"].items():
                percentage = count / summary['total_records'] * 100
                report += f"- {action}：{count}次 ({percentage:.1f}%)\n"
            report += "\n"
        
        if "feel_distribution" in summary:
            report += "### 😊 身体感受\n"
            for feel, count in summary["feel_distribution"].items():
                report += f"- {feel}：{count}次\n"
            report += "\n"
        
        # 根据评分生成建议
        avg_score = summary['avg_score']
        if avg_score >= 85:
            report += "### 🎉 综合评价\n"
            report += "您的训练表现非常出色！动作标准，姿态优美。继续保持当前训练节奏，"
            report += "建议适当增加训练强度或尝试新的动作类型，以获得更好的效果。\n\n"
            report += "**下一阶段建议**：\n"
            report += "1. 继续保持规范的动作姿势\n"
            report += "2. 可以尝试增加训练组数或重量\n"
            report += "3. 注重核心力量训练\n"
        elif avg_score >= 75:
            report += "### 💪 综合评价\n"
            report += "您的训练状态良好，动作质量较高。继续坚持，注重细节，"
            report += "您会看到更大的进步。\n\n"
            report += "**下一阶段建议**：\n"
            report += "1. 注意动作的完整幅度\n"
            report += "2. 控制动作速度，注重离心收缩\n"
            report += "3. 加强薄弱部位的练习\n"
        else:
            report += "### 📈 综合评价\n"
            report += "您的训练正在逐步进步中。建议多关注动作规范性，"
            report += "不要急于追求数量，先把每个动作做标准。\n\n"
            report += "**改进重点**：\n"
            report += "1. 从基础动作开始，确保姿势正确\n"
            report += "2. 放慢动作速度，感受肌肉发力\n"
            report += "3. 必要时寻求专业指导\n"
        
        report += f"""
---
*报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*数据来源：健身姿态检测系统*

💡 温馨提示：运动前后记得热身和拉伸，保持充足休息！
"""
        
        return report


# ============================================================
# 命令行入口
# ============================================================

if __name__ == "__main__":
    import sys
    import os
    
    # 导入当前目录的模块
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    # 报告模式
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        print("📝 生成训练报告...")
        
        # 加载数据
        data_file = "data/fitness_records.csv"
        if os.path.exists(data_file):
            df = pd.read_csv(data_file)
            api = OllamaAPI()
            report = api.generate_report(df)
            print("\n" + "=" * 60)
            print("📄 训练报告")
            print("=" * 60)
            print(report)
        else:
            print(f"❌ 数据文件不存在：{data_file}")
    
    # 单次训练分析模式
    elif len(sys.argv) > 1 and sys.argv[1] == "single":
        print("🔍 单次训练分析...")
        
        # 创建示例单次训练数据
        single_data = {
            "action_name": "深蹲",
            "score": 75,
            "feedback": [
                "左右腿发力不均匀，注意平衡",
                "躯干过于前倾，保持背部挺直"
            ],
            "metrics": {
                "left_knee_angle": 95,
                "right_knee_angle": 110,
                "trunk_angle": 155,
                "visibility_score": 0.95
            },
            "repetition_count": 15,
            "duration": 5,
            "timestamp": "2024-01-15 10:30"
        }
        
        api = OllamaAPI()
        analysis = api.analyze_single_training(single_data)
        print("\n" + "=" * 60)
        print("🏋️  单次训练分析报告")
        print("=" * 60)
        print(analysis)
    
    else:
        print("=" * 60)
        print("Ollama API 训练分析工具")
        print("=" * 60)
        print("用法：")
        print("  python ollama_api.py report # 生成训练报告（多次训练数据分析）")
        print("  python ollama_api.py single # 单次训练分析")
        print("")
        print("前提条件：")
        print("1. 安装并启动Ollama服务：ollama serve")
        print("2. 下载模型：ollama pull qwen3.5:0.8b")
        print("=" * 60)
