# -*- coding: utf-8 -*-
"""从 results 重新计算并重绘答辩材料中的全部统计图。

运行方式（本目录）：

    cd code
    python plot.py

输入只有 results 下的预测结果 CSV，不读取任何 Excel、docx、pptx：

    results/{hnmr,cnmr,combine}/{easy,medium,hard}/<模型目录>/{with,without}_formula.csv

输出写到 figures/：

    word_fig1_overall.png … word_fig4_paired.png       答辩报告图 1–4
    ppt_hnmr_with_formula.png … ppt_combine_without_formula.png
                                                       答辩 PPT 第 6–10 页图表
    ppt_{easy,medium,hard}_{with,without}_formula.png  答辩 PPT 第 11–12 页图表
    data/<同名>.csv                                    每张图对应的分层数据

统计口径：
    - 判对数 = 结果 CSV 中 Correct 为真的行数；题量为该条件的总行数；
    - 三档难度题量固定为 easy 53 / medium 38 / hard 24；
    - 「MiniMax 组合方案」不是单独跑出来的模型：氢谱、碳谱取
      minimax-m2.1-highspeed，联合谱取 minimax-m2.7，按谱种拼成一条序列；
    - hy3-preview 的「氢谱·有分子式·困难」当时未跑完，缺该文件，
      因此该条件只收录 91 题（37 对），图上留空并标注。
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import fontManager
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
DATA_DIR = FIG_DIR / "data"

# 三档难度及其题量；断言用它发现漏题或结果文件被重跑污染
LEVELS = [("easy", "Easy", 53), ("medium", "Medium", 38), ("hard", "Hard", 24)]
SPECTRA = [("hnmr", "氢谱 ¹H"), ("cnmr", "碳谱 ¹³C"), ("combine", "碳氢联合")]
FORMS = [("with", "有分子式"), ("without", "无分子式")]
SPECTRUM_CN = {"hnmr": "氢谱", "cnmr": "碳谱", "combine": "联合谱"}

# 固定展示顺序：报告用名、PPT 坐标轴名、发布日期、results 目录名、颜色
MODELS = [
    ("DeepSeek-V4-Pro", "DeepSeek V4-Pro", "2026/4/24", "deepseek-v4-pro", "#176D9C"),
    ("Qwen3.6-Plus", "Qwen3.6-Plus", "2026/4/2", "qwen3.6-plus", "#D68345"),
    ("MiMo-V2.5-Pro", "MiMo-V2.5-Pro", "2026/4/28", "mimo-v2.5-pro", "#338E79"),
    ("Doubao-Seed-2.0-Pro", "豆包 Seed-2.0-Pro", "2026/2/14", "doubao-seed-2.0-pro", "#9B638E"),
    ("Kimi-K2.5", "Kimi-K2.5", "2026/1/27", "kimi-k2.5", "#7B81BD"),
    ("混元 hy3-preview", "混元 hy3-preview", "2026/4/23", "hy3-preview", "#78634B"),
    ("MiMo-V2-Flash", "MiMo-V2-Flash", "2025/12/16", "mimo-v2-flash", "#6E94A8"),
    ("Qwen-Max", "Qwen-Max", "2025/9/24", "qwen-max", "#B08968"),
    ("MiniMax M2.1-hs", "MiniMax M2.1-hs", "2025/12/23", "minimax-m2.1-highspeed", "#A9A9A9"),
]
# 联合谱只跑了 6 个主力模型 + minimax-m2.7
MODEL_M27 = ("MiniMax M2.7", "MiniMax M2.7", "2026/3/18", "minimax-m2.7", "#A9A9A9")

# 「MiniMax 组合方案」按谱种取不同版本的结果
MINI_SOURCE = {"hnmr": "minimax-m2.1-highspeed", "cnmr": "minimax-m2.1-highspeed", "combine": "minimax-m2.7"}
COMBINED = "minimax-combined"
COMBINED_DOC = "MiniMax 组合方案"
COMBINED_COLOR = "#A9A9A9"

# PPT 图表按「难度」「谱种」区分颜色，与幻灯片内原生图表的配色一致
LEVEL_COLORS = ["#166987", "#299881", "#BA711F"]      # Easy / Medium / Hard
SPECTRUM_COLORS = ["#166987", "#258571", "#A55A12"]   # 氢谱 / 碳谱 / 联合谱

# 各图使用的模型序列（组合方案按谱种解析）
SERIES_FIG1 = [m[3] for m in MODELS[:5]] + [COMBINED]       # 只保留六条件齐备的模型
SERIES_FIG2 = [m[3] for m in MODELS[:8]] + [COMBINED]       # 九行热图
SERIES_FIG3 = [m[3] for m in MODELS[:6]] + [COMBINED]       # 七条难度曲线
SERIES_FIG4 = [m[3] for m in MODELS[:8]] + [COMBINED]       # 九组有/无分子式对比
SERIES_RESIDUE = [m[3] for m in MODELS[:5]]                 # 折线图只用五个主力模型


def _setup_font() -> None:
    """注册并启用微软雅黑，保证任何机器上中文都不出现方块。"""
    for name in ("msyh.ttc", "msyhbd.ttc"):
        path = Path("C:/Windows/Fonts") / name
        if path.is_file():
            fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 11,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ---------------------------------------------------------------------------
# 取数：code/results 是唯一数据源
# ---------------------------------------------------------------------------


def _correct_mask(series: pd.Series) -> pd.Series:
    """把 Correct 列归一成布尔值，兼容 True / "1" / "1.0" 等写法。"""
    return series.astype(str).str.strip().str.lower().isin({"1", "1.0", "true", "yes"})


def load_stats() -> dict:
    """扫描 results 目录，返回 {(谱种, 分子式, 难度, 模型目录): (判对数, 题量)}。

    已存在的文件如果行数与标准题量不符，说明结果被重跑或漏跑覆盖过，直接报错，
    这是本脚本唯一能发现数据污染的地方。
    """
    stats: dict = {}
    problems: list[str] = []
    for spectrum, _ in SPECTRA:
        for level, _, expected in LEVELS:
            for model_row in MODELS + [MODEL_M27]:
                model_dir = model_row[3]
                for form, _ in FORMS:
                    path = RESULTS / spectrum / level / model_dir / f"{form}_formula.csv"
                    if not path.is_file():
                        continue  # 未测的条件直接跳过（hy3 的氢谱·困难·有分子式）
                    frame = pd.read_csv(path, low_memory=False)
                    if "Correct" not in frame.columns:
                        problems.append(f"{path} 缺少 Correct 列")
                        continue
                    if len(frame) != expected:
                        problems.append(f"{path} 行数 {len(frame)}，应为 {expected}")
                    correct = int(_correct_mask(frame["Correct"]).sum())
                    stats[(spectrum, form, level, model_dir)] = (correct, len(frame))
    if problems:
        raise SystemExit("结果文件与预期不符，请先确认数据：\n  " + "\n  ".join(problems))
    return stats


STATS: dict = {}


def _resolve(spectrum: str, model_key: str) -> str:
    """把「组合方案」解析成该谱种实际使用的模型目录。"""
    return MINI_SOURCE[spectrum] if model_key == COMBINED else model_key


def get_cell(spectrum: str, model_key: str, form: str, level: str):
    """返回某条件某难度的 (判对数, 题量)；无数据时返回 None。"""
    return STATS.get((spectrum, form, level, _resolve(spectrum, model_key)))


def get_condition(spectrum: str, model_key: str, form: str):
    """返回某条件三档合并后的 (判对数, 题量)；无数据时返回 None。"""
    total_correct = 0
    total_rows = 0
    for level, _, _ in LEVELS:
        cell = get_cell(spectrum, model_key, form, level)
        if cell is None:
            continue
        total_correct += cell[0]
        total_rows += cell[1]
    return (total_correct, total_rows) if total_rows else None


def pct(correct: int, total: int) -> float:
    return 100.0 * correct / total


def doc_label(model_key: str) -> str:
    """报告图里的模型名（组合方案单独命名）。"""
    if model_key == COMBINED:
        return COMBINED_DOC
    if model_key == MODEL_M27[3]:
        return MODEL_M27[0]
    return next(m[0] for m in MODELS if m[3] == model_key)


def doc_color(model_key: str) -> str:
    if model_key in (COMBINED, MODEL_M27[3]):
        return COMBINED_COLOR
    return next(m[4] for m in MODELS if m[3] == model_key)


def ppt_label(model_row) -> str:
    """PPT 图里的坐标轴标签：模型名 + 发布日期，图内换行显示。"""
    return f"{model_row[1]}\n({model_row[2]})"


# ---------------------------------------------------------------------------
# 输出：PNG + 同名 CSV
# ---------------------------------------------------------------------------


def save(fig, stem: str, rows: list[dict]) -> None:
    """保存图片到 code/figures/<stem>.png，并把画图用的数据写到 data/<stem>.csv。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    columns = ["figure", "spectrum", "formula", "level", "model", "correct", "total", "accuracy"]
    pd.DataFrame(rows, columns=columns).to_csv(
        DATA_DIR / f"{stem}.csv", index=False, encoding="utf-8-sig"
    )
    print(f"  已生成 {png_path.relative_to(ROOT)}")


def row(stem: str, spectrum: str, model: str, form: str, level: str, cell) -> dict:
    """组装一行 CSV 记录；cell 为空时判对数与正确率留空。"""
    correct, total = cell if cell else (None, None)
    accuracy = round(pct(correct, total), 2) if (correct is not None and total) else None
    return {
        "figure": stem,
        "spectrum": spectrum,
        "formula": form,
        "level": level,
        "model": doc_label(model),
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
    }


# ---------------------------------------------------------------------------
# 答辩报告 图 1–4
# ---------------------------------------------------------------------------


def fig_overall() -> None:
    """图1：完整六条件下各模型/组合方案的总正确率（690 题）。"""
    stem = "word_fig1_overall"
    data = []
    for model_key in SERIES_FIG1:
        correct = 0
        total = 0
        for spectrum, _ in SPECTRA:
            for form, _ in FORMS:
                cell = get_condition(spectrum, model_key, form)
                if cell:
                    correct += cell[0]
                    total += cell[1]
        data.append((model_key, correct, total))

    # 与报告一致：按正确率降序排列
    data.sort(key=lambda item: item[1] / item[2], reverse=True)

    fig, ax = plt.subplots(figsize=(12.6, 6.86))
    rows = []
    for i, (model_key, correct, total) in enumerate(data):
        accuracy = pct(correct, total)
        ax.barh(i, accuracy, color=doc_color(model_key), height=0.55)
        ax.text(accuracy + 1.0, i, f"{accuracy:.2f}%   ({correct}/{total})", va="center", fontsize=12)
        rows.append(row(stem, "全部", model_key, "全部", "全部", (correct, total)))
    ax.set_yticks(range(len(data)), [doc_label(m[0]) for m in data], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("六个条件合并的全样本正确率（%）", fontsize=12, labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4E7EB", linewidth=0.7)
    ax.set_title("总正确率：完整六条件的模型／组合方案", fontsize=19, loc="left", pad=14)
    fig.subplots_adjust(left=0.20, right=0.975, bottom=0.115, top=0.905)
    save(fig, stem, rows)


def fig_heatmap() -> None:
    """图2：九行模型 × 六个条件的总体正确率热图，分母 115。"""
    stem = "word_fig2_heatmap"
    columns = [(spectrum, form) for form, _ in FORMS for spectrum, _ in SPECTRA]
    column_labels = [f"{'有' if form == 'with' else '无'}分子式\n{label}" for form, _ in FORMS
                     for _, label in SPECTRA]

    matrix = []
    rows = []
    notes = {}
    for i, model_key in enumerate(SERIES_FIG2):
        values = []
        for j, (spectrum, form) in enumerate(columns):
            cell = get_condition(spectrum, model_key, form)
            if cell is None:
                values.append(np.nan)
                notes[(i, j)] = "版本更新\n未补测"
                rows.append(row(stem, spectrum, model_key, form, "全部", None))
                continue
            correct, total = cell
            if total != 115:  # hy3 氢谱·有分子式只收录 91 题
                values.append(np.nan)
                notes[(i, j)] = f"未完成\n{correct}/{total} 已收录"
                rows.append(row(stem, spectrum, model_key, form, "全部", (correct, total)))
                continue
            values.append(pct(correct, total))
            rows.append(row(stem, spectrum, model_key, form, "全部", (correct, total)))
        matrix.append(values)

    fig, ax = plt.subplots(figsize=(12.6, 7.978))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#ECEFF2")
    image = ax.imshow(np.ma.masked_invalid(np.array(matrix)), vmin=0, vmax=100, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(columns)), column_labels, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(SERIES_FIG2)), [doc_label(m) for m in SERIES_FIG2], fontsize=12)
    ax.tick_params(length=0, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SERIES_FIG2), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)

    for (i, j), text in notes.items():
        ax.text(j, i, text, ha="center", va="center", fontsize=11, color="#5B6672")
    for i, values in enumerate(matrix):
        for j, value in enumerate(values):
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}%", ha="center", va="center", fontsize=12,
                    color="white" if value >= 64 else "#253341")

    colorbar_ax = fig.add_axes([0.905, 0.16, 0.018, 0.68])
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("全样本正确率（%）", fontsize=11)
    colorbar.outline.set_visible(False)
    ax.set_title("国内大模型 NMR 结构识别：总体正确率", fontsize=20, loc="left", pad=44)
    fig.subplots_adjust(left=0.185, right=0.885, bottom=0.045, top=0.845)
    save(fig, stem, rows)


def fig_difficulty() -> None:
    """图3：2×3 分面折线，展示各模型在三档难度上的正确率变化。"""
    stem = "word_fig3_difficulty"
    fig, axes = plt.subplots(2, 3, figsize=(16, 11.0217), sharey=True, sharex=True)
    rows = []
    for row_index, (form, _) in enumerate(FORMS):
        for col_index, (spectrum, label) in enumerate(SPECTRA):
            ax = axes[row_index][col_index]
            for model_key in SERIES_FIG3:
                values = []
                for level, _, _ in LEVELS:
                    cell = get_cell(spectrum, model_key, form, level)
                    values.append(np.nan if cell is None else pct(*cell))
                    rows.append(row(stem, spectrum, model_key, form, level, cell))
                ax.plot(range(len(LEVELS)), values, marker="o", markersize=6, lw=2.2,
                        color=doc_color(model_key), label=doc_label(model_key))
            ax.set_title(f"{'有' if form == 'with' else '无'}分子式 · {label}", fontsize=15, pad=10)
            ax.set_xticks(range(len(LEVELS)), [f"{name}\nn={n}" for _, name, n in LEVELS], fontsize=11)
            ax.set_ylim(-4, 106)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(color="#E7E9ED", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=11)
            if col_index == 0:
                ax.set_ylabel("全样本正确率（%）", fontsize=12)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=7,
               frameon=False, fontsize=12, columnspacing=1.6, handletextpad=0.6)
    fig.suptitle("不同题目难度下的识别表现", fontsize=22, y=0.975)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.055, top=0.855, hspace=0.26, wspace=0.10)
    save(fig, stem, rows)


def fig_paired() -> None:
    """图4：三个谱种下「有/无分子式」的成对横向条形对比。"""
    stem = "word_fig4_paired"
    fig, axes = plt.subplots(1, 3, figsize=(20, 9.695))
    rows = []
    for ax, (spectrum, title) in zip(axes, SPECTRA):
        model_keys = []
        for model_key in SERIES_FIG4:
            if any(get_condition(spectrum, model_key, form) for form, _ in FORMS):
                model_keys.append(model_key)

        for i, model_key in enumerate(model_keys):
            for j, (form, _) in enumerate(FORMS):
                cell = get_condition(spectrum, model_key, form)
                y = i + (-0.18 if j == 0 else 0.18)
                if cell is None:
                    continue
                correct, total = cell
                value = pct(correct, total)
                if total != 115:  # hy3 氢谱·有分子式 只收录 91 题，不画柱
                    ax.text(1, y, f"未完成（{correct}/{total}）", va="center", fontsize=9)
                else:
                    ax.barh(y, value, height=0.32, color=doc_color(model_key),
                            alpha=1.0 if j == 0 else 0.35)
                    ax.text(value + 1, y, f"{value:.2f}", va="center", fontsize=9)
                rows.append(row(stem, spectrum, model_key, form, "全部", cell))

        ax.set_yticks(range(len(model_keys)), [doc_label(m) for m in model_keys])
        ax.invert_yaxis()
        ax.set_xlim(0, 114)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("全样本正确率（%）")
        ax.set_title(title, fontsize=16, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4E7EB", linewidth=0.7)

    fig.suptitle("有／无分子式的总体正确率对比", fontsize=21, y=0.975)
    fig.legend(handles=[Patch(color="#4B6679", label="有分子式"),
                        Patch(color="#BFCCD3", label="无分子式")],
               loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False, fontsize=13)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.855, bottom=0.095, wspace=0.55)
    save(fig, stem, rows)


# ---------------------------------------------------------------------------
# 答辩 PPT 第 6–10 页：按难度分层的簇状柱图
# ---------------------------------------------------------------------------


def ppt_bar(spectrum: str, form: str, models: list, stem: str) -> None:
    """某谱种某分子式条件下，各模型在 Easy/Medium/Hard 上的分组柱图。"""
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    width = 0.26
    rows = []
    for k, (level, level_name, _) in enumerate(LEVELS):
        offsets = (k - 1) * width
        for i, model_row in enumerate(models):
            model_key = model_row[3]
            cell = get_cell(spectrum, model_key, form, level)
            rows.append(row(stem, spectrum, model_key, form, level, cell))
            if cell is None:
                continue
            correct, total = cell
            value = pct(correct, total)
            ax.bar(i + offsets, value, width=width * 0.94, color=LEVEL_COLORS[k],
                   label=level_name if i == 0 else None)
            ax.text(i + offsets, value + 1.5, f"{value:.2f}%\n({correct}/{total})",
                    ha="center", va="bottom", fontsize=6, linespacing=1.15)

    ax.set_xticks(range(len(models)), [ppt_label(m) for m in models], fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("全样本正确率（%）")
    ax.set_title(f"{SPECTRUM_CN[spectrum]} · {'有' if form == 'with' else '无'}分子式："
                 f"各难度分层正确率", fontsize=16, pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.86)
    save(fig, stem, rows)


# ---------------------------------------------------------------------------
# 答辩 PPT 第 11–12 页：按难度分面的残基级折线
# ---------------------------------------------------------------------------


def ppt_residue(level: str, level_name: str, form: str, stem: str) -> None:
    """某难度某分子式条件下，五个主力模型在三个谱种上的正确率折线。"""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    rows = []
    markers = ["o", "s", "^"]
    # 同一横坐标上三条曲线挨得很近，取值相同的情况也存在（如 Easy 的氢谱与碳谱）。
    # 每个横坐标按数值高低分配标注位：最高的一条放点上方，中间一条放点左侧、
    # 最低一条放点右侧，标注颜色跟随所属曲线；白色衬底把身后的曲线压住，
    # 标注因此能贴着数据点摆放而不被线条穿过。
    label_slots = [(0, 11, "center", "bottom"), (-12, 0, "right", "center"), (12, 0, "left", "center")]
    label_box = {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    values_by_series = []
    for index, (spectrum, label) in enumerate(SPECTRA):
        values = []
        for model_key in SERIES_RESIDUE:
            cell = get_cell(spectrum, model_key, form, level)
            rows.append(row(stem, spectrum, model_key, form, level, cell))
            values.append(np.nan if cell is None else pct(*cell))
        values_by_series.append(values)
        ax.plot(range(len(SERIES_RESIDUE)), values, marker=markers[index], markersize=7,
                lw=2.2, color=SPECTRUM_COLORS[index], label=label)
    for x in range(len(SERIES_RESIDUE)):
        present = sorted(
            (values_by_series[i][x], i) for i in range(len(SPECTRA))
            if not np.isnan(values_by_series[i][x])
        )
        for rank, (value, series_index) in enumerate(reversed(present)):
            dx, dy, align, valign = label_slots[rank]
            ax.annotate(f"{value:.1f}%", (x, value), textcoords="offset points",
                        xytext=(dx, dy), ha=align, va=valign, fontsize=8,
                        color=SPECTRUM_COLORS[series_index], bbox=label_box, zorder=5)

    ax.set_xticks(range(len(SERIES_RESIDUE)), [ppt_label(m) for m in MODELS[:5]], fontsize=9)
    ax.set_xlim(-0.45, len(SERIES_RESIDUE) - 0.45)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("全样本正确率（%）")
    ax.set_title(f"{level_name} · {'有' if form == 'with' else '无'}分子式：三谱种对比",
                 fontsize=16, pad=34)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.18, top=0.82)
    save(fig, stem, rows)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def print_summary() -> None:
    """打印模型 × 六条件总表，方便人眼快速核对。"""
    print("\n模型 × 六条件（判对/题量）：")
    header = ["模型"] + [f"{SPECTRUM_CN[sp]}-{'有' if form == 'with' else '无'}"
                         for form, _ in FORMS for sp, _ in SPECTRA]
    print("  " + "".join(f"{text:<16}" for text in header))
    for model_key in SERIES_FIG2:
        cells = []
        for form, _ in FORMS:
            for spectrum, _ in SPECTRA:
                cell = get_condition(spectrum, model_key, form)
                cells.append("-" if cell is None else f"{cell[0]}/{cell[1]}")
        print("  " + "".join(f"{text:<16}" for text in [doc_label(model_key)] + cells))


def main() -> int:
    global STATS
    if not RESULTS.is_dir():
        print(f"找不到结果目录：{RESULTS}", file=sys.stderr)
        return 1
    _setup_font()
    STATS = load_stats()
    print("数据加载完成，开始绘图……")

    fig_overall()
    fig_heatmap()
    fig_difficulty()
    fig_paired()

    ppt_bar("hnmr", "with", MODELS, "ppt_hnmr_with_formula")
    ppt_bar("hnmr", "without", MODELS, "ppt_hnmr_without_formula")
    ppt_bar("cnmr", "with", MODELS, "ppt_cnmr_with_formula")
    ppt_bar("cnmr", "without", MODELS, "ppt_cnmr_without_formula")
    ppt_bar("combine", "with", MODELS[:6] + [MODEL_M27], "ppt_combine_with_formula")
    ppt_bar("combine", "without", MODELS[:6] + [MODEL_M27], "ppt_combine_without_formula")

    for level, level_name, _ in LEVELS:
        ppt_residue(level, level_name, "with", f"ppt_{level}_with_formula")
        ppt_residue(level, level_name, "without", f"ppt_{level}_without_formula")

    print(f"\n完成：16 张 PNG → {FIG_DIR.relative_to(ROOT)}，16 个 CSV → {DATA_DIR.relative_to(ROOT)}")
    print_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
