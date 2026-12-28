# LoomLocal (v1.0)

**100% Local-First、跨平台（macOS / Windows）的跨模态语义搜索引擎与本地知识操作系统。**
所有文件解析、OCR、向量推理、语义聚类、图谱构建与引文问答均完全在本机运行，**零云端上传**。

---

## 核心特性（v1.0）

### 1. 全格式增量索引管线
- **代码与实验**：基于 `tree-sitter` AST 按函数/类切片，保留限定符号名与精确起止行号；原生支持 Jupyter Notebook (`.ipynb`) 按 Markdown / Code / Output 单元索引。
- **文档与课件**：Markdown 按标题面包屑与行号切片；PDF 通过 `PyMuPDF` 逐页提取、离线渲染（含 48 页 LRU 缓存）并对扫描页自动触发本地 `RapidOCR`；原生解析 PowerPoint (`.pptx` 含演讲者备注) 与 Word (`.docx` 含标题层级与表格)。
- **截图与图片**：本地 `RapidOCR`（ONNX）提取中英混排文字与可点击复制的坐标框（bbox），生成 WebP 缩略图；低字数架构图/流程图自动提取离线视觉元信息，并支持按需开启 **100% 本机回环 Ollama VLM** 深度图像理解。
- **实时增量与版本化缓存**：`watchdog` 1.5s 防抖监听 + 写入稳定性检测 + 启动补扫；版本化 `ocr_cache`、`vision_cache` 与 `embedding_cache` 让文件移动/重命名秒级复用。

### 2. 单库 SQLite 混合检索 + 免入库「以图/以文件搜相似」
- 单文件 `data/index.db` 集成 `WAL` 模式、`FTS5`（`jieba` + 驼峰/下划线拆词）、`sqlite-vec`（原生 `modality` / `modified_at` 过滤内 KNN + 多模态分枝合并）与 RRF 融合排序。
- 自然语言时间与类型意图解析（如“上个月 C++ 字符串匹配的报错截图”“讲特征值正交化的那页笔记”），支持收藏星标与自定义 `#标签` 筛选、同文档多处命中步进导航（`上一处 / 下一处`）。
- **以图/以文件反向检索**：点击「以图/文件搜」或直接拖入任意图片/代码/文档，内存态解析并反查本地相似资料，绝不污染索引库。

### 3. 问知识库 · 跨模态可溯源综合 Studio
- **跨模态证据重排 + 图谱 1-hop 证据扩展**：命中代码时自动带出关联的报错截图与排查笔记。
- **零依赖离线综合 + 本机 Ollama 流式升级**：无需安装任何大模型即可生成带 `[1]` `[2]` 可点击引用的结构化中文综合报告；若本机运行 Ollama（仅限回环地址），自动通过 SSE 流式生成更流畅的综合回答，不可达时无缝降级。
- 点击回答正文或证据链中的任意 `[n]`，右侧分栏立刻定位到原文件的精确代码行、PDF 页码、PPT 幻灯片或 OCR 文字框；支持本地问答历史持久化。

### 4. 全局交互式知识图谱 v2（拖拽排版 · 主题星团 · 最短路径）
- 免 LLM 自动建边（显式双链、文件名提及、DF 剪枝后的限定符号共现、报错签名匹配、同时段跨模态语义共振），支持任意文件间**手工固定关联边**（自动重建时持久保留）。
- 全画布力导向布局支持**拖拽节点自由排版**、滚轮缩放、一键切换「主题星团着色 / 文件类型着色」，以及基于带跳数约束 Dijkstra 的**最短关联路径查找**。

### 5. 洞察、时光河流、专题合集与 `⌘K` 命令面板
- **纯 NumPy 端侧语义分析**：球面 k-means++ 自动发现主题星团并用 c-TF-IDF 自动命名；自动扫描完全重复/语义近似冗余文档、知识孤岛与高频核心实体。
- **时光河流 & 专题合集**：按天/按月浏览知识沉淀时间线；创建专题合集并一键导出含目录、路径、标签、核心摘录与关联边的 Markdown 知识报告。
- **Spotlight 级全局命令面板（`⌘K`）**：秒切四大视图（搜索 / 问知识库 / 知识图谱 / 洞察）、直达任意本地资料、切换浅/深色石墨极简主题或直接提问。

### 6. 本地 stdio MCP Server（8 大标准工具）
纯 Python 标准库实现 JSON-RPC 2.0 stdio MCP Server（[backend/mcp_server.py](backend/mcp_server.py)），让 Antigravity、Codex CLI、Claude Code 等 AI 编程助手 100% 离线检索你的本地知识库：
- `loom_search` / `loom_ask` / `loom_find_path` / `loom_find_similar`
- `loom_get_insights` / `loom_get_document` / `loom_get_related` / `loom_list_tags`

```json
{
  "mcpServers": {
    "loom-local": {
      "command": "/path/to/LoomLocal/.venv/bin/python",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "/path/to/LoomLocal"
    }
  }
}
```

---

## 快速开始

### 环境准备（Python 3.11 + Node.js）

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 启动开发环境

```bash
# 1. 生成多模态演示数据集（代码 / Markdown / PDF / PPTX / DOCX / Notebook / 截图）
.venv/bin/python scripts/generate_fixtures.py

# 2. 一键启动后端（127.0.0.1:8765）与前端（127.0.0.1:5173）
bash scripts/dev.sh
```

> 本地 ONNX 向量模型默认使用 `intfloat/multilingual-e5-small`（384 维，极速低内存），可在应用内「搜索范围 → 高级与诊断」或通过环境变量切换：
> - 高精度中英代码模型：`LOCAL_KG_EMBEDDING_MODEL=BAAI/bge-m3 bash scripts/dev.sh`
> - 零下载离线哈希模式（单测/调试）：`LOCAL_KG_EMBEDDING_MODEL=hash-fallback bash scripts/dev.sh`

### 打包 macOS 原生 ARM64 `.app`（无需 Rust，数秒完成）

```bash
bash scripts/build_macos_app.sh
# 产物：dist/LoomLocal.app（约 1.1 MB）
open dist/LoomLocal.app
```

> 内置原生 ARM64 Swift + `WKWebView` 窗口、菜单栏常驻图标、全局呼出快捷键（`⌥Space` / `⌘⇧K`）、原生文件夹选择器（`NSOpenPanel`）、拖拽文件夹即刻索引与本地引擎生命周期托管。

### 打包 Tauri 2 跨平台桌面端（Windows / macOS）

```bash
cd src-tauri && cargo tauri dev
```

### 运行全量自动化测试

```bash
.venv/bin/pytest -q tests/test_engine.py tests/test_v04.py tests/test_v10.py
```

---

## 技术架构

| 层级 | 技术栈 |
| :--- | :--- |
| **本地引擎** | Python 3.11 · FastAPI · Uvicorn · SQLite (`WAL` + `FTS5` + `sqlite-vec`) |
| **多模态解析** | `tree-sitter` · `PyMuPDF` · `RapidOCR (ONNX)` · `python-pptx` · `python-docx` · `Pillow` |
| **端侧智能** | `onnxruntime` (`multilingual-e5-small` / `bge-m3`) · 纯 NumPy 球面聚类 · 可选本机回环 Ollama |
| **桌面界面** | React 18 · TypeScript · Vite · 石墨极简浅/深双主题 · 原生 ARM64 Swift (`WKWebView`) / Tauri 2 |
| **AI 生态接入** | 零外部依赖 JSON-RPC 2.0 stdio MCP Server（8 工具） |
