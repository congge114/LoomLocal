"""Generate realistic cross-modal fixtures (code + Markdown + PDF + screenshots).

Run with: .venv/bin/python scripts/generate_fixtures.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from docx import Document as DocxDocument
from pptx import Presentation
import pymupdf
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_ROOT / "fixtures"

# Try macOS / Linux / Windows fonts with CJK + ASCII monospace coverage
CJK_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
MONO_FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def write_code_and_markdown() -> None:
    src_dir = FIXTURES_DIR / "src"
    notes_dir = FIXTURES_DIR / "notes"
    src_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)

    cpp_code = """#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace algo {

std::vector<int> build_lps_table(const std::string& pattern) {
    std::vector<int> lps(pattern.size(), 0);
    int len = 0;
    for (size_t i = 1; i < pattern.size();) {
        if (pattern[i] == pattern[len]) {
            lps[i++] = ++len;
        } else if (len != 0) {
            len = lps[len - 1];
        } else {
            lps[i++] = 0;
        }
    }
    return lps;
}

// KMP 字符串匹配实现：修复 pattern 为空或索引越界导致的 out_of_range 报错
int kmp_string_match(const std::string& text, const std::string& pattern) {
    if (pattern.empty()) {
        throw std::invalid_argument("KMP pattern must not be empty");
    }
    auto lps = build_lps_table(pattern);
    size_t i = 0;
    size_t j = 0;
    while (i < text.size()) {
        if (text.at(i) == pattern.at(j)) {
            ++i;
            ++j;
            if (j == pattern.size()) {
                return static_cast<int>(i - j);
            }
        } else if (j != 0) {
            j = static_cast<size_t>(lps.at(j - 1));
        } else {
            ++i;
        }
    }
    return -1;
}

}  // namespace algo
"""
    (src_dir / "kmp_matcher.cpp").write_text(cpp_code, encoding="utf-8")

    py_code = '''"""Linear algebra helpers: Gram-Schmidt orthogonalization & symmetric eigenspace."""
from __future__ import annotations

import math
from typing import Sequence


def gram_schmidt_orthogonalize(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    """对一组线性无关特征向量执行施密特正交化（Gram-Schmidt orthogonalization）。"""
    basis: list[list[float]] = []
    for raw in vectors:
        v = [float(x) for x in raw]
        for u in basis:
            dot_vu = sum(a * b for a, b in zip(v, u))
            dot_uu = sum(a * a for a in u)
            if dot_uu > 1e-12:
                proj = dot_vu / dot_uu
                v = [a - proj * b for a, b in zip(v, u)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm > 1e-12:
            basis.append([a / norm for a in v])
    return basis


def verify_orthogonal_eigenvectors(v1: Sequence[float], v2: Sequence[float]) -> bool:
    """检查实对称矩阵不同特征值对应的特征向量是否正交（内积趋近于 0）。"""
    inner = sum(a * b for a, b in zip(v1, v2))
    return abs(inner) < 1e-9
'''
    (src_dir / "linalg_utils.py").write_text(py_code, encoding="utf-8")

    md_note_cpp = """# C++ 字符串匹配 KMP 排错记录

## 现象描述

上个月在调试 `kmp_matcher.cpp` 的 `kmp_string_match` 函数时，触发了 `std::out_of_range` 报错，见报错截图 `cpp_kmp_segfault_error.png`。

## 根因分析

1. 当回退指针 `j` 为 0 时误访问了 `lps.at(j - 1)`，无符号 `size_t` 下溢成 `18446744073709551615`。
2. 边界条件需要把 `else if (j != 0)` 提前，避免访问 `lps[-1]`。

## 关联源码

- 实现文件：[kmp_matcher.cpp](../src/kmp_matcher.cpp)
- 核心函数：`kmp_string_match`、`build_lps_table`
"""
    (notes_dir / "cpp_kmp_debug_note.md").write_text(md_note_cpp, encoding="utf-8")

    md_note_linalg = """# 线性代数复习笔记

## 第三章 特征值与特征向量

实对称矩阵具有非常优良的谱性质：所有特征值均为实数，且可以正交对角化。

## 第四章 特征值正交化与施密特正交化

1. **不同特征值对应的特征向量天然正交**：若 $A^T = A$ 且 $\\lambda_1 \\neq \\lambda_2$，则 $v_1^T v_2 = 0$。
2. **重特征值子空间的正交化**：若某个特征值重数大于 1，同一特征子空间内选出的线性无关特征向量不一定正交，需要用 **Gram-Schmidt 施密特正交化**（对应 `gram_schmidt_orthogonalize` in [linalg_utils.py](../src/linalg_utils.py)）将其化为标准正交基，从而构造正交矩阵 $Q$ 满足 $Q^T A Q = \\Lambda$。
3. 详细讲义推导见 `linear_algebra_lecture.pdf` 第 3 页。
"""
    (notes_dir / "linear_algebra_notes.md").write_text(md_note_linalg, encoding="utf-8")


def write_pdf_lecture() -> None:
    docs_dir = FIXTURES_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = docs_dir / "linear_algebra_lecture.pdf"

    doc = pymupdf.open()
    cjk_font_path = next((p for p in CJK_FONT_CANDIDATES if os.path.exists(p)), None)

    pages_content = [
        (
            "线性代数讲义 第 1 页：向量空间与基底",
            [
                "1.1 线性组合与线性无关性",
                "给定向量组 v1, v2, ..., vk，若仅当全零系数时线性组合为零，则称其线性无关。",
                "极大线性无关组构成该向量空间的基底（Basis），向量个数称为维数。",
            ],
        ),
        (
            "线性代数讲义 第 2 页：矩阵秩与线性方程组",
            [
                "2.1 初等行变换与行阶梯形矩阵",
                "矩阵的秩等于其行空间与列空间的维数，也等于非零奇异值个数。",
                "齐次线性方程组 Ax = 0 的解空间维数为 n - rank(A)。",
            ],
        ),
        (
            "线性代数讲义 第 3 页：实对称矩阵与特征值正交化",
            [
                "3.1 特征值正交化核心定理（Spectral Theorem & Orthogonalization）",
                "实对称矩阵 A 属于不同特征值的特征向量彼此正交（v1 · v2 = 0）。",
                "对于 k 重特征值，特征子空间内需执行施密特正交化（Gram-Schmidt orthogonalization），",
                "单位化后拼成正交矩阵 Q，实现正交相似对角化 Q^T A Q = Lambda。",
                "参考代码函数：gram_schmidt_orthogonalize 与 verify_orthogonal_eigenvectors。",
            ],
        ),
    ]

    for title, lines in pages_content:
        page = doc.new_page(width=595, height=842)
        fname = "china-s"
        page.insert_text((50, 80), title, fontname=fname, fontsize=18)
        y = 135
        for line in lines:
            page.insert_text((50, y), line, fontname=fname, fontsize=12)
            y += 28

    # Page 4: pure scanned-image page (no text layer!) to verify scanned-PDF OCR fallback
    scan_img = Image.new("RGB", (1100, 1400), color=(252, 250, 245))
    draw = ImageDraw.Draw(scan_img)
    f_title = load_font(CJK_FONT_CANDIDATES, 42)
    f_body = load_font(CJK_FONT_CANDIDATES, 30)
    draw.text((70, 90), "扫描版补充页：正交投影与最小二乘法", fill=(20, 20, 20), font=f_title)
    draw.text((70, 200), "正交投影矩阵 P = Q Q^T 满足 P^2 = P 且 P^T = P。", fill=(30, 30, 30), font=f_body)
    draw.text((70, 270), "在超定方程 Ax = b 求解中，残差向量 b - Ax 正交于列空间 Col(A)。", fill=(30, 30, 30), font=f_body)
    draw.text((70, 340), "正规方程 A^T A x = A^T b 可通过 QR 正交分解数值稳定求解。", fill=(30, 30, 30), font=f_body)
    tmp_scan = docs_dir / "_tmp_scan_p4.png"
    scan_img.save(tmp_scan)
    p4 = doc.new_page(width=595, height=842)
    p4.insert_image(pymupdf.Rect(20, 20, 575, 822), filename=str(tmp_scan))
    doc.save(pdf_path, garbage=4, deflate=True)
    doc.close()
    tmp_scan.unlink(missing_ok=True)


def write_screenshots() -> None:
    shot_dir = FIXTURES_DIR / "screenshots"
    shot_dir.mkdir(parents=True, exist_ok=True)

    # 1. C++ KMP error screenshot (timestamped ~30 days ago -> "上个月")
    err_img = Image.new("RGB", (1280, 760), color=(24, 27, 34))
    draw = ImageDraw.Draw(err_img)
    f_head = load_font(CJK_FONT_CANDIDATES, 30)
    f_mono = load_font(MONO_FONT_CANDIDATES, 26)
    f_cjk = load_font(CJK_FONT_CANDIDATES, 26)

    draw.rectangle([0, 0, 1280, 58], fill=(38, 43, 54))
    draw.text((28, 12), "Terminal - clang++ kmp_matcher.cpp (C++ 字符串匹配测试报错)", fill=(235, 240, 248), font=f_head)

    lines = [
        ("$ clang++ -std=c++20 -O0 -g src/kmp_matcher.cpp -o kmp_test && ./kmp_test", (148, 226, 213), f_mono),
        ("Running KMP string matching benchmark on text_len=4096...", (205, 214, 244), f_mono),
        ("libc++abi: terminating due to uncaught exception of type std::out_of_range:", (243, 139, 168), f_mono),
        ("  vector::at: __n (which is 18446744073709551615) >= this->size() (which is 12)", (243, 139, 168), f_mono),
        ("Frame #0: algo::kmp_string_match(std::string const&, std::string const&)", (250, 179, 135), f_mono),
        ("          at src/kmp_matcher.cpp:42", (250, 179, 135), f_mono),
        ("Frame #1: algo::build_lps_table(std::string const&) at src/kmp_matcher.cpp:15", (205, 214, 244), f_mono),
        ("Process finished with exit code 134 (SIGABRT)", (243, 139, 168), f_mono),
        ("排查备忘：C++ 字符串匹配 KMP 回退时 j=0 越界访问 lps.at(j-1) 导致报错", (249, 226, 175), f_cjk),
    ]
    y = 95
    for text, color, font in lines:
        draw.text((34, y), text, fill=color, font=font)
        y += 66

    err_path = shot_dir / "cpp_kmp_segfault_error.png"
    err_img.save(err_path)

    # Set mtime to ~25-32 days ago (clearly inside "上个月")
    now = time.time()
    last_month_ts = now - 30 * 86400
    os.utime(err_path, (last_month_ts, last_month_ts))
    # Also set the matching debug note near the same session (12 min later) to test temporal+semantic graph!
    debug_note = FIXTURES_DIR / "notes" / "cpp_kmp_debug_note.md"
    if debug_note.exists():
        os.utime(debug_note, (last_month_ts + 720, last_month_ts + 720))

    # 2. Whiteboard/note screenshot about eigenvalue orthogonalization
    note_img = Image.new("RGB", (1200, 720), color=(250, 248, 242))
    draw2 = ImageDraw.Draw(note_img)
    f_t2 = load_font(CJK_FONT_CANDIDATES, 36)
    f_b2 = load_font(CJK_FONT_CANDIDATES, 28)
    draw2.text((50, 50), "线代课堂白板截图：特征值正交化步骤", fill=(25, 35, 55), font=f_t2)
    draw2.text((50, 140), "1. 求实对称矩阵 A 的特征多项式 det(A - lambda*I) = 0", fill=(40, 45, 55), font=f_b2)
    draw2.text((50, 215), "2. 对重特征值子空间做 Gram-Schmidt 施密特正交化", fill=(40, 45, 55), font=f_b2)
    draw2.text((50, 290), "3. 验证不同特征向量正交：verify_orthogonal_eigenvectors", fill=(40, 45, 55), font=f_b2)
    draw2.text((50, 365), "4. 单位化得到正交矩阵 Q，满足 Q^T A Q = Lambda", fill=(40, 45, 55), font=f_b2)
    note_shot = shot_dir / "eigen_orthogonal_whiteboard.png"
    note_img.save(note_shot)


def write_office_and_notebook_fixtures() -> None:
    docs_dir = FIXTURES_DIR / "docs"
    src_dir = FIXTURES_DIR / "src"
    shot_dir = FIXTURES_DIR / "screenshots"
    docs_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    shot_dir.mkdir(parents=True, exist_ok=True)

    # 1. PowerPoint lecture (.pptx) with 3 slides + speaker notes
    prs = Presentation()
    layout_title = prs.slide_layouts[0]
    layout_content = prs.slide_layouts[1]

    s1 = prs.slides.add_slide(layout_title)
    s1.shapes.title.text = "深度学习架构导论：Transformer 与注意力机制"
    s1.placeholders[1].text = "课程讲义 · 本地离线搜索测试课件"

    s2 = prs.slides.add_slide(layout_content)
    s2.shapes.title.text = "Transformer 位置编码（Positional Encoding）"
    tf2 = s2.placeholders[1].text_frame
    tf2.text = "正弦与余弦位置编码为自注意力注入序列顺序信息：PE(pos, 2i) = sin(pos / 10000^(2i/d))。"
    p2 = tf2.add_paragraph()
    p2.text = "旋转位置编码（RoPE）通过二维正交旋转矩阵实现相对位置感知，长度外推更稳定。"
    s2.notes_slide.notes_text_frame.text = (
        "课堂补充：正交矩阵旋转性质可对照复习 linear_algebra_lecture.pdf 第 3 页的特征值正交化。"
    )

    s3 = prs.slides.add_slide(layout_content)
    s3.shapes.title.text = "多头自注意力与缩放点积计算"
    tf3 = s3.placeholders[1].text_frame
    tf3.text = "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V。"
    p3 = tf3.add_paragraph()
    p3.text = "KV Cache 可避免自回归解码阶段重复计算历史 Token 的 Key 与 Value。"
    prs.save(docs_dir / "transformer_lecture.pptx")

    # 2. Word document (.docx) with headings & table
    wdoc = DocxDocument()
    wdoc.add_heading("本地混合检索引擎架构设计文档", level=1)
    wdoc.add_paragraph("本文档记录 LoomLocal 的混合检索、RRF 融合与隐私隔离规范。")
    wdoc.add_heading("混合检索与 RRF 融合排序", level=2)
    wdoc.add_paragraph(
        "同时执行 FTS5 关键词 BM25 检索与 sqlite-vec 本地向量近邻检索，使用倒数排名融合（RRF, k=60）合并多路结果，兼顾精确代码符号与自然语言语义。"
    )
    tbl = wdoc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "检索通道"
    tbl.cell(0, 1).text = "擅长场景"
    tbl.cell(1, 0).text = "FTS5 + sqlite-vec"
    tbl.cell(1, 1).text = "中英混合报错、PDF 页码、PPT 课件与代码函数"
    wdoc.save(docs_dir / "project_design_spec.docx")

    # 3. Jupyter Notebook (.ipynb) referencing gram_schmidt_orthogonalize
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 实对称矩阵特征向量正交化实验\n",
                    "本 Notebook 演示调用 `gram_schmidt_orthogonalize` 对重特征值子空间做施密特正交化验证。\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": [
                    "from linalg_utils import gram_schmidt_orthogonalize, verify_orthogonal_eigenvectors\n",
                    "basis = gram_schmidt_orthogonalize([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])\n",
                    "print('is_orthogonal =', verify_orthogonal_eigenvectors(basis[0], basis[1]))\n",
                ],
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["is_orthogonal = True\n"],
                    }
                ],
            },
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (src_dir / "eigen_experiment.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. Low-text / pure-visual architecture diagram (zero text, tests visual metadata / VLM fallback)
    diag_img = Image.new("RGB", (960, 540), color=(24, 26, 31))
    d = ImageDraw.Draw(diag_img)
    boxes = [(70, 190, 260, 340, (59, 130, 246)), (385, 190, 575, 340, (20, 184, 166)), (700, 190, 890, 340, (139, 92, 246))]
    for x1, y1, x2, y2, col in boxes:
        d.rounded_rectangle([x1, y1, x2, y2], radius=16, fill=(36, 40, 48), outline=col, width=4)
    d.line([(260, 265), (385, 265)], fill=(148, 163, 184), width=4)
    d.line([(575, 265), (700, 265)], fill=(148, 163, 184), width=4)
    diag_img.save(shot_dir / "system_architecture_flowchart.png")


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    write_code_and_markdown()
    write_pdf_lecture()
    write_screenshots()
    write_office_and_notebook_fixtures()
    print(f"Generated fixtures in {FIXTURES_DIR}")


if __name__ == "__main__":
    main()
