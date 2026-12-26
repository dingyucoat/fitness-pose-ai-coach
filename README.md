<div align="center">

# 💪 健身姿态检测 + AI 训练报告系统

**基于 MediaPipe Pose 与本地 Ollama 大模型的居家健身姿态评估与训练报告系统**

上传一张图片或一段视频，即可获得带 33 个人体关键点的标注画面、0–100 分动作评分与可执行的改进建议，并自动沉淀为可查询、可视化的训练记录。**全部推理与数据留在本地。**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-PoseLandmarker-0097A7)
![Ollama](https://img.shields.io/badge/Ollama-qwen3.5%3A0.8b-000000)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## 📸 界面预览

| 图片检测 · 关键点标注与评分 | 视频检测 · 逐帧统计与综合评价 |
| :---: | :---: |
| ![图片检测](screenshots/图片1.png) | ![视频检测](screenshots/图片2.png) |

| 训练记录查询与筛选 | 训练数据可视化 |
| :---: | :---: |
| ![记录查询](screenshots/图片3.png) | ![数据可视化](screenshots/图片4.png) |

| AI 训练分析报告 |
| :---: |
| ![AI训练报告](screenshots/图片5.png) |

---

## ✨ 功能特性

- 🖼️ **图片姿态检测**：单张图片提取 33 个人体关键点，计算关节角度并给出动作评分与改进建议
- 🎬 **视频逐帧检测**：对视频逐帧分析，输出带关键点/骨架标注的结果视频（保存到 `output/`），并汇总平均分、最高/最低分、主要问题与综合评价
- 🧠 **运动类型自动识别**：基于关节角度规则自动判断 深蹲 / 俯卧撑 / 平板支撑 / 弓步 / 开合跳，也可手动指定
- 📐 **可解释的评分模型**：按各动作的关节角度、躯干直线度、左右对称性等维度加权评分（0–100），并给出对应等级
- 💬 **双通道反馈**：内置规则引擎生成即时改进建议；接入 Ollama 后由本地大模型分析整段视频/单次训练并输出更专业的报告
- 🛡️ **自动降级**：Ollama 未启动、模型缺失或返回空响应时自动切换为本地反馈/模拟报告，流程不中断
- 📊 **训练记录管理**：检测结果自动写入 `data/fitness_records.csv`，支持录入、CSV 导入、多条件筛选、排序、编辑、删除
- 📈 **数据可视化**：动作类型分布、评分分布、训练趋势、身体感受分布及分动作统计明细
- 🤖 **AI 训练报告**：综合历史记录生成结构化报告（训练概况 / 动作质量评估 / 类型分布 / 综合评语 / 改进建议），支持一键下载
- 📥 **数据导出**：CSV 导出与统计摘要导出

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    U[用户<br/>浏览器] --> APP["app.py<br/>Streamlit 六标签页界面"]

    APP -->|图片 / 视频| PD["pose_detect.py<br/>PoseDetector"]
    APP -->|历史记录| OA["ollama_api.py<br/>OllamaAPI"]
    APP <--> DB[("data/fitness_records.csv")]

    subgraph CV[计算机视觉流水线]
        PD --> MP["MediaPipe PoseLandmarker<br/>pose_landmarker_lite.task"]
        MP --> M["calculate_pose_metrics<br/>33 关键点 → 关节角度"]
        M --> T["detect_motion_type<br/>动作类型识别"]
        T --> S["_score_* 评分<br/>0-100"]
        S --> F["_generate_feedback<br/>改进建议"]
    end

    F -->|视频全部帧统计| OA
    OA -->|"HTTP localhost:11434"| OL["Ollama 本地大模型<br/>qwen3.5:0.8b"]
    OL -.->|不可用时降级| LOCAL["本地规则 / 模拟报告"]
    PD --> OUT["output/output_*.mp4<br/>标注结果视频"]
```

**检测流水线**：`读取帧 → PoseLandmarker 推理 → 计算角度指标 → 识别动作类型 → 评分 → 生成反馈`。图片走单帧流程；视频会累计全部帧的分析结果，在结尾调用 `analyze_batch_frames()` 一次送给大模型（或本地汇总）得出整体评价。

---

## 🧰 技术栈

| 层次 | 技术 | 说明 |
| --- | --- | --- |
| 交互界面 | Streamlit ≥ 1.30 | 单页六标签页 Web 应用，响应式布局 |
| 姿态估计 | MediaPipe Tasks (`PoseLandmarker`) | 轻量模型 `pose_landmarker_lite.task`，CPU 可实时运行 |
| 图像/视频处理 | OpenCV 4.8、Pillow、NumPy | 解码、绘制骨架与关键点、视频写出 |
| 数据与可视化 | pandas、Matplotlib、Seaborn、SciPy | 记录管理、图表统计 |
| 大模型 | Ollama + `qwen3.5:0.8b` | 本地 HTTP 接口 `localhost:11434`，支持流式输出 |
| 中文渲染 | Source Han Sans CN OTF | OpenCV 绘图中文字体，已在仓库附带 |

---

## 📁 目录结构

```text
fitness-pose-ai-coach/
├── app.py                          # Streamlit 主应用（六标签页：数据录入/姿态检测/数据查询/统计可视化/AI报告/数据导出）
├── pose_detect.py                  # 姿态检测核心：关键点、角度、动作识别、评分、反馈、图片/视频处理
├── ollama_api.py                   # Ollama 大模型客户端：训练报告、姿势对比、批量帧分析（含无模型时的模拟输出）
├── process_data.py                 # 公开数据集清洗脚本：input_data/*.csv → input_data/已处理的/*.csv
├── requirements.txt                # Python 依赖
├── pose_landmarker_lite.task       # MediaPipe 姿态关键点模型（已随仓库提供，无需联网下载）
├── SourceHanSansCN-Regular.otf     # 中文字体（OpenCV 在画面上绘制中文建议时使用）
├── data/
│   └── fitness_records.csv         # 训练记录（运行后自动维护）
├── input/
│   └── pic/                        # 示例图片 101 张，覆盖 5 类动作
├── input_data/
│   ├── fitness analysis.csv        # 公开健身习惯调查数据
│   ├── gym_members_data.csv        # 公开健身会员训练数据
│   └── 已处理的/                   # process_data.py 清洗后的结果
├── screenshots/                    # 运行截图（README 预览用）
├── AI使用记录.md                   # 开发过程中 AI 辅助解决的问题与采纳方式
├── 数据来源说明.md                 # 数据来源、数据清洗与脱敏说明
├── 项目说明书.docx / .pdf          # 课程项目说明书
├── README.md
└── LICENSE
```

> 为避免仓库过大，以下大体积媒体**未纳入版本库**（`.gitignore` 已忽略）：`input/video/` 中的 4 段示例视频（约 39 MB）、`讲解视频.mp4`（约 81 MB）、运行时生成的 `output/` 标注视频（最高 200+ MB）。视频检测功能可用任意本地动作视频直接复现。

---

## 🚀 快速开始

### 1. 环境准备

```bash
conda create -n fitness python=3.10 -y
conda activate fitness
pip install -r requirements.txt
```

> 仓库已包含模型文件与字体，无需额外下载 MediaPipe 模型；若 `mediapipe` 与 `numpy` 出现版本冲突，可先尝试 `pip install "numpy<2"`。

### 2. 启动 Web 应用

```bash
streamlit run app.py
# 浏览器打开 http://localhost:8501
```

### 3. （可选）启动本地大模型

```bash
# 安装 Ollama：https://ollama.com/download
ollama pull qwen3.5:0.8b
ollama serve            # 默认监听 http://localhost:11434
```

未安装或未启动 Ollama 时系统仍可完整运行：评分、建议、可视化均由本地规则完成，AI 报告会改用内置模拟文本，界面会提示大模型状态。

### 4. （可选）命令行调试

```bash
python pose_detect.py            # 交互菜单：1=快速演示（内置测试数据） 2=手动输入文件路径
python ollama_api.py report      # 基于 data/fitness_records.csv 直接生成训练报告
```

---

## 📖 使用指南

应用启动后顶部为六个标签页：

| 标签页 | 功能 | 操作要点 |
| --- | --- | --- |
| 📝 数据录入 | 手动添加一条训练记录，或从 CSV 批量导入 | 填写日期、动作、时长、评分、次数、感受、备注；支持预览最近记录 |
| 🎥 姿态检测 | 图片检测 / 视频检测 | 选择模式 → 选择运动类型（或自动检测）→ 上传文件 → 点击「开始检测」；结果即时展示标注画面、综合评分、识别类型与改进建议，并自动保存记录 |
| 🔍 数据查询 | 按日期范围、动作类型、身体感受筛选并排序 | 支持编辑与删除记录（修改后自动刷新并写回 CSV） |
| 📈 统计可视化 | 动作类型分布、评分分布、训练趋势、感受分布、分动作统计表 | 图表随筛选数据实时更新 |
| 🤖 AI报告生成 | 一键生成训练分析报告 | 调用本地大模型流式输出，支持下载报告；无 Ollama 时输出模拟报告 |
| 📥 数据导出 | 导出完整 CSV / 统计摘要 | 可直接下载或预览 |

**检测小贴士**：画面中只保留一人、全身入镜、光线充足、避免逆光，效果最佳；视频建议 ≤ 1080p。

---

## 📏 识别与评分规则

### 支持的运动类型

| 运动类型 | 主要判定特征 | 评分重点 |
| --- | --- | --- |
| 深蹲 | 膝角 < 140°、躯干 > 110°、手臂自然下垂（肘角 > 150°） | 膝盖角度接近 105°（50 分）、躯干挺直（30 分）、左右对称（20 分）；几乎未下蹲时判为低分 |
| 俯卧撑 | 肘部弯曲 < 130°、肩胯高度接近、头部位置偏低 | 肘部角度、身体直线度、头部位置 |
| 平板支撑 | 肩胯同高且躯干接近水平（偏离 180° < 35°）、肘角 < 140°（优先判定，避免误判为深蹲） | 身体水平度、臀部位置、肘部角度 |
| 弓步 | 一侧膝角 < 130°、另一侧 > 150° | 前后腿角度、身体稳定性 |
| 开合跳 | 双脚水平间距 > 0.2、手臂伸展（肘角 > 160°） | 手臂过顶、双腿打开幅度、跳跃表现 |
| 站立 / 未知 | 膝角 > 150° 且躯干接近直立 | 不属于训练动作，仅作占位识别 |

> 识别顺序为 `平板支撑 → 俯卧撑 → 深蹲 → 弓步 → 开合跳 → 站立/未知`，规则位于 `pose_detect.py::detect_motion_type()`，可按需调整阈值。

### 评分等级

| 分数区间 | 等级 | 说明 |
| --- | --- | --- |
| 90–100 | 优秀 | 动作标准，继续保持 |
| 80–89 | 良好 | 动作基本正确，小幅优化空间 |
| 70–79 | 一般 | 需注意动作规范 |
| 60–69 | 较差 | 存在明显动作问题，需重点改进 |
| < 60 | 差 | 动作严重不标准，建议先纠正再训练 |

---

## 🗂️ 数据说明

### 训练记录 `data/fitness_records.csv`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `record_id` | int | 记录唯一编号（自增） |
| `train_date` | date | 训练日期 `YYYY-MM-DD` |
| `action_name` | string | 运动类型（深蹲 / 俯卧撑 / 平板支撑 / 弓步 / 开合跳） |
| `train_duration` | float | 训练/检测时长（秒） |
| `action_score` | int | 动作评分 0–100 |
| `train_times` | int | 动作次数 / 分析帧数 |
| `feel` | string | 身体感受（优秀 / 良好 / 一般 / 较差） |
| `remark` | string | 备注或自动汇总的评价与建议 |

### 数据来源

| 数据 | 位置 | 来源 |
| --- | --- | --- |
| 示例图片（101 张） | `input/pic/` | 网络公开健身图片，用于功能测试与演示 |
| 示例视频（4 段，未入库） | 原项目 `input/video/` | 公开健身教学片段与自录片段，体积较大未上传，可自备视频测试 |
| 健身调查数据 | `input_data/fitness analysis.csv` | 公开问卷数据集（阿里云天池） |
| 健身会员数据 | `input_data/gym_members_data.csv` | 公开健身会员训练数据集（和鲸社区） |
| 清洗后数据 | `input_data/已处理的/` | 由 `process_data.py` 生成（字段映射、日期规整、缺失值处理） |
| 人体关键点 | 运行时 | MediaPipe Pose 实时检测的 33 个关键点坐标与置信度 |

详细说明见 [`数据来源说明.md`](数据来源说明.md)：系统不采集姓名、手机号等个人身份信息，所有数据保存在本地，不向第三方服务器发送。

---

## 🧪 复现步骤

1. 按上文安装依赖并启动 `streamlit run app.py`
2. **图片检测**：进入「🎥 姿态检测」→ 图片检测 → 上传 `input/pic/` 中任意图片 → 选择运动类型（或自动检测）→ 开始检测，观察标注图、评分与建议，记录自动入库
3. **视频检测**：切换为视频检测 → 上传任意一段本地动作视频（MP4，建议 5–10 秒、≤1080p）→ 开始检测，等待生成 `output/output_*.mp4` 与整段评价
4. **记录与可视化**：在「🔍 数据查询」「📈 统计可视化」查看新增记录与图表变化
5. **AI 报告**：启动 Ollama 后进入「🤖 AI报告生成」，生成并下载报告
6. **数据处理脚本**：在 `input_data/` 目录下执行 `python ../process_data.py` 可重新生成 `已处理的/*.csv`

---

## 🤖 AI 使用记录（摘要）

开发过程中借助 AI 辅助解决了 5 类问题，完整对话与采纳方式见 [`AI使用记录.md`](AI使用记录.md)：

1. **避免空响应导致的无效调用**：API 返回空时置 `ollama_available=False`，后续使用本地反馈
2. **动作类型识别纠偏**：调整判定顺序（平板支撑优先）、增加躯干角度与手臂下垂约束，修复平板支撑被误判为深蹲
3. **批量帧分析**：视频处理时收集每帧指标，结束后一次性汇总统计数据发给大模型
4. **界面美化**：多列布局、图标、折叠面板、`st.metric` 等
5. **记录编辑/删除与页面刷新**：用 `st.session_state` 管理编辑状态，操作后 `st.rerun()`

---

## ⚠️ 已知问题与注意事项

- **图表中文显示为方块**：Matplotlib 默认字体不含中文（见 `screenshots/图片4.png`）。在 `app.py` 顶部加入以下配置即可修复：
  ```python
  import matplotlib.pyplot as plt
  plt.rcParams["font.sans-serif"] = ["Source Han Sans CN", "SimHei", "Microsoft YaHei"]
  plt.rcParams["axes.unicode_minus"] = False
  ```
- **首次检测较慢**：模型首次加载需要数秒，之后会复用检测器实例
- **视频耗时与体积**：逐帧分析速度取决于视频长度与 CPU；输出视频写到 `output/`，不纳入版本管理
- **大模型依赖**：AI 报告质量取决于本机 Ollama 与所选模型；没有 Ollama 时为演示性质的模拟文本
- **动作识别为规则法**：角度阈值针对标准机位（正侧面、全身入镜）调校，机位变化可能需要重新调参
- **依赖版本**：`requirements.txt` 固定了 OpenCV 4.8.0.74 等版本；如遇 `mediapipe` 导入报错，请核对 Python 3.10 与 NumPy 版本

---

## 📄 项目文档

- [`项目说明书.pdf`](项目说明书.pdf) / [`项目说明书.docx`](项目说明书.docx)：需求分析、系统设计、功能实现与测试
- [`数据来源说明.md`](数据来源说明.md)：数据来源、清洗与脱敏
- [`AI使用记录.md`](AI使用记录.md)：AI 辅助开发记录

---

## 👤 作者

**丁瑜** · 上海体育大学 数据科学与大数据技术专业
课程：Python + 数据可视化 期末大作业

## 📜 License

本项目以 [MIT License](LICENSE) 开源，仅供学习与交流使用。示例图片与视频来自网络公开资源，版权归原作者所有。
