"""Figures for research/ONBOARDING.md -> research/figures/*.png

Charts read their numbers from research/outputs/*.csv (nothing is typed in by hand).
Diagrams describe the plan and the pilot procedure.
Run from repo root:  python research/make_figures.py
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT, DATA = Path("research/figures"), Path("research/outputs")
OUT.mkdir(exist_ok=True)

# palette (light surface)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_DARK, BLUE_TINT = "#257de0", "#1757ac", "#e8f2fe"
GREY_FILL, GREY_MARK, WHITE = "#f4f4f4", "#b5b5b5", "#ffffff"
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"])

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.facecolor": WHITE})


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def vn(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("saved", OUT / name)


# ---------------------------------------------------------------- diagram helpers (1 unit = 1/100 inch)
def canvas(w, h):
    fig = plt.figure(figsize=(w / 100, h / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), kind="plain", center=True, tsize=10.5, lsize=9):
    fc, ec, tc, lc = {"plain": (WHITE, AXIS, INK, INK2), "soft": (GREY_FILL, GREY_FILL, INK, INK2),
                      "focus": (BLUE_TINT, BLUE, INK, INK), "solid": (BLUE_DARK, BLUE_DARK, WHITE, WHITE)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", fc=fc, ec=ec, lw=1.2))
    tx, ha = (x + w / 2, "center") if center else (x + 14, "left")
    step = 17
    y0 = y + h / 2 - step * len(lines) / 2
    ax.text(tx, y0, title, ha=ha, va="center", fontsize=tsize, fontweight="bold", color=tc)
    for i, s in enumerate(lines):
        ax.text(tx, y0 + step * (i + 1) + 1, s, ha=ha, va="center", fontsize=lsize, color=lc)


def arrow(ax, x1, y1, x2, y2, color=INK2, dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))


def heading(ax, title, sub=None, x=24):
    ax.text(x, 26, title, fontsize=13.5, fontweight="bold", va="center")
    if sub:
        ax.text(x, 50, sub, fontsize=9.5, color=INK2, va="center")


# ---------------------------------------------------------------- 1. overview
def fig_overview():
    fig, ax = canvas(900, 560)
    heading(ax, "Bức tranh tổng thể đề tài", "Vị trí bước segment và ba tầng công việc")
    box(ax, 24, 78, 210, 70, "Ảnh chụp lưỡi", ["lab · thiết bị · điện thoại"], "soft")
    box(ax, 330, 78, 240, 70, "SEGMENT", ["tách vùng lưỡi (trọng tâm)"], "solid", tsize=12)
    box(ax, 666, 78, 210, 70, "Phân tích dấu hiệu", ["màu, rêu, nứt, dấu răng"], "soft")
    arrow(ax, 238, 113, 326, 113); arrow(ax, 574, 113, 662, 113)
    tiers = [
        ("Tầng 3 · Phương pháp", "G6: thích nghi nguồn mới bằng nhãn tạm do SAM sinh (dự phòng G7)", "Q4", "Pilot đạt, cần xác nhận"),
        ("Tầng 2 · Phân tích", "G3, G4/G9: nguyên nhân mức tụt; lỗi mask ảnh hưởng dấu hiệu", "Q2 · Q3", "Chưa làm"),
        ("Tầng 1 · Nền", "G1, G2: benchmark nhiều model trên 3 nguồn, nhiều seed", "Q1", "Mới có baseline U-Net"),
    ]
    for i, (name, desc, q, status) in enumerate(tiers):
        y = 192 + i * 96
        box(ax, 24, y, 852, 82, "", [], "focus" if i == 2 else "plain")
        ax.text(44, y + 28, name, fontsize=11.5, fontweight="bold", va="center")
        ax.text(44, y + 55, desc, fontsize=9.5, color=INK2, va="center")
        ax.text(856, y + 28, f"Trả lời {q}", fontsize=9.5, ha="right", va="center", fontweight="bold", color=BLUE_DARK)
        ax.text(856, y + 55, status, fontsize=9.5, ha="right", va="center", color=INK2)
    ax.text(24, 502, "Đọc từ dưới lên: tầng dưới là nền cho tầng trên; mỗi tầng vẫn cho kết quả dùng được độc lập.",
            fontsize=9.5, color=INK2, va="center")
    ax.text(24, 526, "Q1–Q4: câu hỏi nghiên cứu ở mục 2 của tài liệu.", fontsize=9.5, color=INK2, va="center")
    save(fig, "01_overview.png")


# ---------------------------------------------------------------- 2. pilot flow
def fig_pilot_flow():
    fig, ax = canvas(900, 520)
    heading(ax, "Pilot G6: thích nghi sang ảnh điện thoại mà không cần vẽ mask", "Nguồn: BioHit (có mask) → Đích: SM-Tongue (coi như chưa có mask)")
    box(ax, 24, 80, 250, 82, "1 · Train model nguồn", ["U-Net trên BioHit", "210 ảnh có mask"], "plain")
    box(ax, 325, 80, 250, 82, "2 · Dự đoán thô", ["600 ảnh điện thoại", "lấy hộp quanh vùng lớn nhất"], "plain")
    box(ax, 626, 80, 250, 82, "3 · SAM sinh nhãn tạm", ["SAM ViT-B + hộp", "→ mask tinh hơn"], "focus")
    arrow(ax, 278, 121, 321, 121); arrow(ax, 579, 121, 622, 121)
    box(ax, 626, 224, 250, 82, "4 · Lọc nhãn", ["giữ khi IoU(SAM, U-Net) ≥ 0,6", "còn 444 / 600 ảnh"], "focus")
    box(ax, 325, 224, 250, 82, "5 · Fine-tune", ["BioHit + tối đa 420 ảnh", "có nhãn tạm, 8 epoch"], "plain")
    box(ax, 24, 224, 250, 82, "6 · Chấm điểm", ["409 ảnh test SM-Tongue", "Dice so với mask thật"], "solid")
    arrow(ax, 751, 166, 751, 220); arrow(ax, 622, 265, 579, 265); arrow(ax, 321, 265, 278, 265)
    box(ax, 24, 350, 852, 66, "Mask thật của SM-Tongue chỉ dùng để chấm điểm (bước 6) và chẩn đoán chất lượng nhãn",
        ["không dùng để huấn luyện hay chọn model"], "soft")
    ax.text(24, 448, "Hai đối chứng cùng xuất phát từ model ở bước 1:", fontsize=10, fontweight="bold", va="center")
    ax.text(24, 472, "(a) tự huấn luyện bằng mask của chính U-Net, bỏ SAM;   (b) chỉ fine-tune thêm trên BioHit.", fontsize=9.5, color=INK2, va="center")
    ax.text(24, 496, "Nếu hai đối chứng không tăng mà nhánh SAM tăng, mức tăng đến từ nhãn do SAM sinh.", fontsize=9.5, color=INK2, va="center")
    save(fig, "02_pilot_flow.png")


# ---------------------------------------------------------------- 3. cross-dataset heatmap
def fig_matrix():
    r = rows("baseline_cross_unet.csv")
    keys, labels = ["biohit", "expert", "sm"], ["BioHit", "Tongue-Expert", "SM-Tongue"]
    M = np.array([[next(float(x["dice"]) for x in r if x["train"] == a and x["test"] == b) for b in keys] for a in keys])
    fig = plt.figure(figsize=(9, 5.6))
    fig.text(0.03, 0.945, "Đổi nguồn ảnh thì Dice tụt: đường chéo cao hơn mọi ô còn lại", fontsize=13.5, fontweight="bold")
    fig.text(0.03, 0.895, "U-Net train từ đầu, 210 ảnh mỗi nguồn · MỘT lần chạy, chỉ đọc như hiện tượng", fontsize=9.5, color=INK2)
    ax = fig.add_axes([0.19, 0.04, 0.78, 0.70])
    ax.imshow(M, cmap=RAMP, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, vn(M[i, j]), ha="center", va="center", fontsize=14, fontweight="bold" if i == j else "normal",
                    color=WHITE if M[i, j] > 0.72 else INK)
    ax.set_xticks(range(3), labels, fontsize=10.5); ax.set_yticks(range(3), labels, fontsize=10.5)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True); ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which="minor", color=WHITE, lw=3); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    fig.text(0.58, 0.825, "Test trên →", ha="center", fontsize=10, color=INK2)
    fig.text(0.03, 0.765, "Train trên ↓", fontsize=10, color=INK2)
    save(fig, "03_cross_dataset.png")


# ---------------------------------------------------------------- 4. seed variance
def fig_seeds():
    r = rows("seed_variance.csv")
    first, repeat = {}, []
    for x in r:
        if x["seed"] in first: repeat.append(x)
        else: first[x["seed"]] = x
    keys, labels = ["biohit", "expert", "sm"], ["BioHit (cùng nguồn)", "Tongue-Expert", "SM-Tongue (điện thoại)"]
    fig = plt.figure(figsize=(9, 4.6))
    fig.text(0.03, 0.935, "Cùng một cách train, kết quả trên ảnh điện thoại dao động mạnh", fontsize=13.5, fontweight="bold")
    fig.text(0.03, 0.875, "U-Net train trên BioHit · mỗi chấm là một lần chạy · checkpoint tốt nhất theo val", fontsize=9.5, color=INK2)
    ax = fig.add_axes([0.23, 0.2, 0.55, 0.57])
    for i, k in enumerate(keys):
        v = np.array([float(x[f"best_val_{k}"]) for x in first.values()])
        ax.plot([v.min(), v.max()], [i, i], color=GRID, lw=7, solid_capstyle="round", zorder=1)
        ax.scatter(v, np.full(len(v), i), s=70, color=BLUE, edgecolor=WHITE, lw=1.5, zorder=3,
                   label="5 seed khác nhau" if i == 0 else None)
        rv = [float(x[f"best_val_{k}"]) for x in repeat]
        ax.scatter(rv, np.full(len(rv), i), s=70, facecolor=WHITE, edgecolor=BLUE_DARK, lw=1.8, zorder=4,
                   label="chạy lại seed 0" if i == 0 else None)
        ax.plot([v.mean()] * 2, [i - .22, i + .22], color=INK, lw=1.8, zorder=5, label="trung bình (5 seed)" if i == 0 else None)
        sd = v.std(ddof=1)
        ax.text(1.03, i, f"{vn(v.mean())} ± {vn(sd, 4 if sd < 0.001 else 3)}", transform=ax.get_yaxis_transform(), fontsize=11, va="center", fontweight="bold")
    ax.text(1.03, 1.05, "trung bình ± độ lệch chuẩn", transform=ax.transAxes, fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(range(3), labels, fontsize=10.5); ax.set_ylim(2.5, -.5); ax.set_xlim(0.5, 1.0)
    ax.set_xticks(np.arange(.5, 1.01, .1), [vn(t, 1) for t in np.arange(.5, 1.01, .1)])
    ax.set_xlabel("Dice (trục bắt đầu từ 0,5)", fontsize=9.5)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.005))
    save(fig, "04_seed_variance.png")


# ---------------------------------------------------------------- 5. pilot results
def fig_pilot_results():
    r = {x["variant"]: float(x["sm_test_dice"]) for x in rows("pilot_g6.csv")}
    items = [("Không thích nghi", "0_no_adaptation", False),
             ("Đối chứng: tự huấn luyện (mask U-Net)", "1_self_training_unet_masks", False),
             ("Đối chứng: fine-tune thêm trên BioHit", "4_control_biohit_only_finetune", False),
             ("Nhãn tạm SAM, không lọc", "2_sam_pseudo_unfiltered", True),
             ("Nhãn tạm SAM, có lọc", "3_sam_pseudo_filtered", True)]
    fig = plt.figure(figsize=(9, 4.4))
    fig.text(0.03, 0.93, "Chỉ hai biến thể dùng nhãn SAM làm Dice trên ảnh điện thoại tăng rõ", fontsize=13.5, fontweight="bold")
    fig.text(0.03, 0.868, "Dice trên 409 ảnh test SM-Tongue · MỘT lần chạy, một cặp nguồn: tín hiệu, chưa phải kết luận", fontsize=9.5, color=INK2)
    ax = fig.add_axes([0.35, 0.12, 0.58, 0.68])
    for i, (label, key, hi) in enumerate(items):
        ax.barh(i, r[key], height=.56, color=BLUE if hi else GREY_MARK)
        ax.text(r[key] + .012, i, vn(r[key]), va="center", fontsize=11, fontweight="bold" if hi else "normal")
    ax.set_yticks(range(len(items)), [x[0] for x in items], fontsize=10)
    ax.set_ylim(len(items) - .45, -.55); ax.set_xlim(0, 1.08)
    ax.set_xticks(np.arange(0, 1.01, .2), [vn(t, 1) for t in np.arange(0, 1.01, .2)])
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    save(fig, "05_pilot_results.png")


# ---------------------------------------------------------------- 6. roadmap
def fig_roadmap():
    fig, ax = canvas(900, 450)
    heading(ax, "Lộ trình và điểm quyết định", "Các mốc thời gian là ước lượng")
    box(ax, 24, 80, 240, 150, "Giai đoạn 1 · ngay", ["so với dùng thẳng SAM", "đối chứng augmentation", "lặp pilot ≥ 3 seed", "xác nhận nghĩa của NA"], "focus")
    cx, cy = 362, 155
    ax.add_patch(plt.Polygon([(cx, cy - 62), (cx + 66, cy), (cx, cy + 62), (cx - 66, cy)], closed=True, fc=WHITE, ec=BLUE_DARK, lw=1.5))
    ax.text(cx, cy - 10, "G6 còn", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(cx, cy + 10, "hơn rõ?", ha="center", va="center", fontsize=10, fontweight="bold")
    box(ax, 460, 80, 200, 150, "Giai đoạn 2", ["2–4 tuần", "pipeline mới", "thêm model", "ma trận 3–5 seed"], "plain")
    box(ax, 692, 80, 184, 150, "Giai đoạn 3", ["1–3 tháng", "tách nguyên nhân", "G9: dấu hiệu", "viết bản thảo"], "plain")
    arrow(ax, 268, 155, 292, 155); arrow(ax, 432, 155, 456, 155); arrow(ax, 664, 155, 688, 155)
    ax.text(444, 138, "có", fontsize=9.5, ha="center", color=BLUE_DARK, fontweight="bold")
    arrow(ax, cx, cy + 64, cx, 296, INK2, dashed=True)
    ax.text(cx + 12, 262, "không", fontsize=9.5, color=INK2, fontweight="bold", va="center")
    box(ax, 232, 300, 260, 74, "Xem lại tầng 3", ["chuyển sang G7 hoặc bỏ", "tầng 1 và 2 vẫn tiếp tục"], "soft")
    ax.plot([496, 560], [337, 337], color=INK2, lw=1.2, ls=(0, (4, 3))); arrow(ax, 560, 337, 560, 234, INK2, dashed=True)
    ax.text(24, 415, "Dù quyết định thế nào, tầng nền (giai đoạn 2) vẫn được làm.", fontsize=9.5, color=INK2, va="center")
    save(fig, "06_roadmap.png")


if __name__ == "__main__":
    fig_overview(); fig_pilot_flow(); fig_matrix(); fig_seeds(); fig_pilot_results(); fig_roadmap()
