# -*- coding: utf-8 -*-
"""
Лабораторная: интерактивный дашборд (вариант 55 — чат-боты/диалоги).
Студент: Яганов А. И., группа ИВТб-1302.

Локальный запуск (из этой папки dashboard_lab):
  py dashboard_lab_v55.py

Нужно: Python 3.10+, pandas, numpy, matplotlib, seaborn (Tkinter встроен в Python на Windows).
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

# =============================================================================
# НАСТРОЙКИ
# =============================================================================
VARIANT_NUMBER = 55
STUDENT_NAME = "Яганов А. И."
STUDENT_GROUP = "ИВТб-1302"
VARIANT_TITLE = "Чат-боты/Диалоги"

LAB_DIR = Path(__file__).resolve().parent
DATA_CSV_PATH = str(LAB_DIR / "data.csv")


def ensure_data_csv() -> None:
    """Скопировать data.csv из соседней папки awd, если ещё нет в dashboard_lab."""
    dst = Path(DATA_CSV_PATH)
    if dst.is_file():
        return
    src = LAB_DIR.parent / "awd" / "data.csv"
    if src.is_file():
        import shutil

        shutil.copy2(src, dst)
        print(f"Скопировано: {src} -> {dst}")

ROLLING_K = 35
COLUMN_NAMES = ["ts", "bot_id", "turns", "lat", "succ", "fall"]

# =============================================================================
# ГЛОБАЛЬНОЕ СОСТОЯНИЕ
# =============================================================================
df_raw: pd.DataFrame | None = None
df_work: pd.DataFrame | None = None
fig: Figure | None = None
canvas: FigureCanvasTkAgg | None = None
current_chart = "line"
root: tk.Tk | None = None

var_bot: tk.StringVar | None = None
var_agg: tk.StringVar | None = None
var_smooth: tk.BooleanVar | None = None
var_succ_min: tk.DoubleVar | None = None
var_hour: tk.StringVar | None = None
var_succ_band_f: tk.StringVar | None = None
var_fallback: tk.StringVar | None = None
var_scatter_x: tk.StringVar | None = None
var_scatter_y: tk.StringVar | None = None
var_scatter_hue: tk.StringVar | None = None
var_hist_col: tk.StringVar | None = None
var_chart_mode: tk.StringVar | None = None
chart_mode_label_var: tk.StringVar | None = None
status_var: tk.StringVar | None = None
succ_label_var: tk.StringVar | None = None
bot_box: ttk.Combobox | None = None
_slider_redraw_job: str | None = None

NUMERIC_COLS = ("lat", "succ", "turns", "fall", "engagement", "lat_per_turn")
SCATTER_COLS = ("lat", "succ", "turns", "fall", "engagement")
CHART_NAMES = {
    "line": "Линейный",
    "bar": "Столбчатый",
    "scatter": "Точечный",
    "hist": "Гистограмма",
}

AGG_MODES = ("mean", "sum", "max", "minimum")
AGG_LABELS = {"mean": "mean", "sum": "sum", "max": "max", "minimum": "min",}

CHART_DISPATCH: dict[str, object] = {}


def resolve_csv_path() -> str:
    path = Path(DATA_CSV_PATH)
    if path.is_file():
        return str(path)
    tmp = tk.Tk()
    tmp.withdraw()
    tmp.attributes("-topmost", True)
    chosen = filedialog.askopenfilename(
        title="Файл data.csv не найден — выберите CSV",
        filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
        initialdir=str(LAB_DIR),
    )
    tmp.destroy()
    if not chosen:
        raise FileNotFoundError(f"Нет {path}\nПоложите data.csv в папку {LAB_DIR}")
    return chosen


def load_data(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла: {path}")
    peek = pd.read_csv(path, nrows=2, header=None)
    first = peek.iloc[0]
    if str(first.iloc[0]).lower() == "ts":
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, header=None, names=COLUMN_NAMES)
    for col in COLUMN_NAMES:
        if col not in df.columns:
            raise ValueError(f"В CSV нет колонки {col}. Ожидаются: {COLUMN_NAMES}")
    return df


def preprocess_data() -> pd.DataFrame:
    if df_raw is None:
        raise RuntimeError("Сначала загрузите данные.")
    df = df_raw.copy()
    df["turns"] = df["turns"].clip(lower=1)
    df["lat"] = df["lat"].clip(lower=0)
    df["succ"] = df["succ"].clip(0.0, 1.0)

    def _iqr_mask(series: pd.Series) -> pd.Series:
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return (series >= lo) & (series <= hi)

    keep = pd.Series(True, index=df.index)
    for _, grp in df.groupby("bot_id", sort=False):
        keep.loc[grp.index] &= _iqr_mask(grp["lat"])
    df = df.loc[keep].copy()

    df["lat_per_turn"] = df["lat"] / df["turns"].replace(0, np.nan)
    df["engagement"] = df["turns"] * df["succ"]
    df = df.sort_values("ts").reset_index(drop=True)
    df["mov_avg_lat"] = df.groupby("bot_id")["lat"].transform(
        lambda s: s.rolling(ROLLING_K, min_periods=1).mean()
    )
    df["diff_succ"] = df.groupby("bot_id")["succ"].diff().abs()

    dt = pd.to_datetime(df["ts"], unit="s", errors="coerce")
    df["session_date"] = dt.dt.date.astype(str)
    df["hour_band"] = pd.cut(
        dt.dt.hour, [-1, 6, 12, 18, 24], labels=["ночь", "утро", "день", "вечер"]
    ).astype(str)
    df["bot_tier"] = pd.cut(
        df["bot_id"], [-1, 20, 40, 60, 200], labels=["tier_A", "tier_B", "tier_C", "tier_D"]
    ).astype(str)
    df["lat_bucket"] = pd.qcut(df["lat"], q=4, labels=["lat_Q1", "lat_Q2", "lat_Q3", "lat_Q4"]).astype(str)
    df["succ_band"] = pd.cut(
        df["succ"], [-0.01, 0.33, 0.66, 1.0], labels=["низкая", "средняя", "высокая"]
    ).astype(str)
    df["fallback_flag"] = np.where(df["fall"] > 0, "есть_fallback", "нет_fallback")
    return df


def get_filtered_slice() -> pd.DataFrame:
    if df_work is None or var_bot is None or var_succ_min is None:
        return pd.DataFrame()
    out = df_work.copy()
    bot = var_bot.get()
    if bot and bot != "все боты":
        out = out.loc[out["bot_id"] == int(bot)]
    out = out.loc[out["succ"] >= float(var_succ_min.get())]
    if var_hour is not None:
        h = var_hour.get()
        if h and h != "все":
            out = out.loc[out["hour_band"] == h]
    if var_succ_band_f is not None:
        sb = var_succ_band_f.get()
        if sb and sb != "все":
            out = out.loc[out["succ_band"] == sb]
    if var_fallback is not None:
        fb = var_fallback.get()
        if fb and fb != "все":
            out = out.loc[out["fallback_flag"] == fb]
    return out


def active_filters_caption() -> str:
    """Краткая подпись активных фильтров (для заголовков графиков)."""
    parts: list[str] = []
    if var_bot is not None and var_bot.get() != "все боты":
        parts.append(f"bot={var_bot.get()}")
    if var_succ_min is not None:
        parts.append(f"succ≥{var_succ_min.get():.2f}")
    if var_hour is not None and var_hour.get() != "все":
        parts.append(var_hour.get())
    if var_succ_band_f is not None and var_succ_band_f.get() != "все":
        parts.append(var_succ_band_f.get())
    if var_fallback is not None and var_fallback.get() != "все":
        parts.append(var_fallback.get())
    return ", ".join(parts) if parts else "все фильтры открыты"

def _agg_func_name() -> str:
    key = var_agg.get() if var_agg else "mean"

    mapping = {
        "mean": "mean",
        "sum": "sum",
        "max": "max",
        "minimum": "min",
    }

    return mapping.get(key, "mean")


def _bar_chart_succ_at_max() -> bool:
    """Ползунок succ ≥ 1.0 (с учётом шага 0.01)."""
    if var_succ_min is None:
        return False
    return float(var_succ_min.get()) >= 0.995


def _apply_bar_lat_yaxis(ax) -> None:
    """При succ≥1: подписи оси lat как 0.1, 0.2… вместо 10, 20… (деление на 100)."""
    if not _bar_chart_succ_at_max():
        return
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 100:.1f}"))


def aggregate_bot_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегация lat по bot_id для столбчатого графика."""
    if df.empty:
        return df
    func = _agg_func_name()
    out = df.groupby("bot_id", as_index=False).agg(lat=("lat", func))
    return out


def clear_figure() -> None:
    if fig is not None:
        fig.clear()


def set_chart_mode(mode: str) -> None:
    """Переключить тип графика по кнопке (один холст — один режим)."""
    global current_chart
    if mode not in CHART_DISPATCH:
        return
    current_chart = mode
    if var_chart_mode is not None:
        var_chart_mode.set(mode)
    if chart_mode_label_var is not None:
        chart_mode_label_var.set(CHART_NAMES.get(mode, mode))
    _redraw_current_chart()
    n = len(get_filtered_slice())
    _set_status(f"Сейчас: {CHART_NAMES.get(mode, mode)} | строк после фильтра: {n:,}")


def plot_line() -> None:
    data = get_filtered_slice()
    clear_figure()
    if fig is None or canvas is None:
        return
    ax = fig.add_subplot(111)
    if data.empty:
        ax.text(0.5, 0.5, "Нет данных после фильтра", ha="center", va="center")
    else:
        plot_df = data.copy()
        if var_smooth and var_smooth.get():
            plot_df["y"] = plot_df["mov_avg_lat"]
            extra = f" (k={ROLLING_K})"
        else:
            plot_df["y"] = plot_df["lat"]
            extra = ""
        plot_df = plot_df.sort_values("ts").head(3000)
        sns.lineplot(data=plot_df, x="ts", y="y", hue="bot_tier", ax=ax, linewidth=1.2)
        ax.set_title(f"lat по времени{extra} | {active_filters_caption()}")
        ax.set_xlabel("ts")
        ax.set_ylabel("lat, мс")
    fig.tight_layout()
    canvas.draw_idle()


def plot_bar() -> None:
    data = get_filtered_slice()
    clear_figure()
    if fig is None or canvas is None:
        return
    ax = fig.add_subplot(111)
    if data.empty:
        ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
    else:
        agg_df = aggregate_bot_stats(data).sort_values("bot_id")
        if agg_df.empty or agg_df["lat"].isna().all():
            ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
        else:
            plot_df = agg_df.copy()
            plot_df["bot_label"] = plot_df["bot_id"].astype(str)
            n = len(plot_df)
            palette = sns.color_palette("viridis", n_colors=max(n, 1))
            sns.barplot(
                data=plot_df,
                x="bot_label",
                y="lat",
                hue="bot_label",
                palette=palette,
                dodge=False,
                legend=False,
                ax=ax,
            )
            _apply_bar_lat_yaxis(ax)
        key = var_agg.get() if var_agg else "mean"
        agg_name = AGG_LABELS.get(key, key)
        ax.set_title(f"lat по bot_id ({agg_name}) | {active_filters_caption()}")
        ax.set_ylabel("lat")
        ax.set_xlabel("bot_id")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    canvas.draw_idle()


def plot_scatter() -> None:
    """Точечный график с фильтрами (оси X/Y и цвет — из панели)."""
    data = get_filtered_slice()
    clear_figure()
    if fig is None or canvas is None:
        return
    ax = fig.add_subplot(111)
    if data.empty:
        ax.text(0.5, 0.5, "Нет данных после фильтров", ha="center", va="center")
    else:
        xcol = var_scatter_x.get() if var_scatter_x else "lat"
        ycol = var_scatter_y.get() if var_scatter_y else "succ"
        hue_col = var_scatter_hue.get() if var_scatter_hue else "succ_band"
        if hue_col == "нет":
            hue_col = None
        sample = data.sample(n=min(5000, len(data)), random_state=55)
        kw: dict = dict(
            data=sample, x=xcol, y=ycol, size="turns", sizes=(15, 120), alpha=0.55, ax=ax
        )
        if hue_col:
            kw["hue"] = hue_col
        sns.scatterplot(**kw)
        ax.set_title(f"Точечный: {xcol} vs {ycol} | {active_filters_caption()}")
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
    fig.tight_layout()
    canvas.draw_idle()


def plot_hist() -> None:
    """Гистограмма распределения выбранного признака."""
    data = get_filtered_slice()
    clear_figure()
    if fig is None or canvas is None:
        return
    ax = fig.add_subplot(111)
    if data.empty:
        ax.text(0.5, 0.5, "Нет данных после фильтров", ha="center", va="center")
    else:
        col = var_hist_col.get() if var_hist_col else "lat"
        hue_raw = var_scatter_hue.get() if var_scatter_hue else "succ_band"
        hue_col = None if hue_raw == "нет" else hue_raw
        sns.histplot(
            data=data,
            x=col,
            hue=hue_col,
            kde=hue_col is not None,
            bins=40,
            multiple="stack" if hue_col else None,
            alpha=0.75,
            ax=ax,
        )
        hue_note = hue_col or "без цвета"
        ax.set_title(f"Гистограмма: {col}, цвет={hue_note} | {active_filters_caption()}")
        ax.set_xlabel(col)
        ax.set_ylabel("частота")
    fig.tight_layout()
    canvas.draw_idle()


def refresh_data() -> None:
    global df_work
    try:
        df_work = preprocess_data()
    except Exception as e:
        messagebox.showerror("Ошибка", str(e))
        return
    _redraw_current_chart()
    _set_status(f"Обновлено: {len(df_work):,} строк")


def open_csv_file() -> None:
    global df_raw
    if root is None:
        return
    path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")], initialdir=str(LAB_DIR))
    if not path:
        return
    try:
        df_raw = load_data(path)
        if var_bot is not None:
            var_bot.set("все боты")
        if bot_box is not None and df_raw is not None:
            ids = sorted(df_raw["bot_id"].unique().astype(int).tolist())
            bot_box["values"] = ["все боты"] + [str(b) for b in ids]
        refresh_data()
        _set_status(f"Загружен: {path}")
    except Exception as e:
        messagebox.showerror("Ошибка", str(e))


def export_plot() -> None:
    if fig is None:
        return
    path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")],
        initialdir=str(LAB_DIR),
        initialfile=f"dashboard_v{VARIANT_NUMBER}_{current_chart}.png",
    )
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
        messagebox.showinfo("Экспорт", f"Сохранено:\n{path}")


def _set_status(text: str) -> None:
    if status_var is not None:
        status_var.set(text)


def _redraw_current_chart() -> None:
    CHART_DISPATCH.get(current_chart, plot_line)()


def _on_filter_change(*_args) -> None:
    """Фильтры обновляют только текущий выбранный график."""
    if current_chart not in CHART_DISPATCH:
        return
    n = len(get_filtered_slice())
    smin = float(var_succ_min.get()) if var_succ_min else 0.0
    _redraw_current_chart()
    name = CHART_NAMES.get(current_chart, current_chart)
    _set_status(f"{name} | succ ≥ {smin:.2f} | строк: {n:,}")


def _on_chart_option_change(*_args) -> None:
    """Параметры точечного/гистограммы — только если этот режим уже выбран."""
    if current_chart in ("scatter", "hist"):
        _on_filter_change()


def _on_succ_slider(value: str) -> None:
    """Плавное обновление при перетаскивании ползунка succ."""
    global _slider_redraw_job
    val = float(value)
    if var_succ_min is not None:
        var_succ_min.set(val)
    if succ_label_var is not None:
        succ_label_var.set(f"{val:.2f}")
    if root is None:
        _on_filter_change()
        return
    if _slider_redraw_job is not None:
        root.after_cancel(_slider_redraw_job)
    _slider_redraw_job = root.after(25, _on_filter_change)


def _register_charts() -> None:
    CHART_DISPATCH.clear()
    CHART_DISPATCH.update(
        {
            "line": plot_line,
            "bar": plot_bar,
            "scatter": plot_scatter,
            "hist": plot_hist,
        }
    )


def build_gui() -> None:
    global root, fig, canvas
    global var_bot, var_agg, var_smooth, var_succ_min, status_var, succ_label_var, bot_box
    global var_hour, var_succ_band_f, var_fallback
    global var_scatter_x, var_scatter_y, var_scatter_hue, var_hist_col
    global var_chart_mode, chart_mode_label_var
    _register_charts()
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    root = tk.Tk()
    root.title(f"Дашборд v{VARIANT_NUMBER}: {VARIANT_TITLE}")
    root.geometry("1180x820")
    root.configure(bg="#f0f2f5")

    ttk.Label(
        root,
        text=f"Вариант {VARIANT_NUMBER} — {VARIANT_TITLE} | {STUDENT_NAME}, {STUDENT_GROUP}",
        font=("Segoe UI", 10, "bold"),
        padding=6,
    ).pack(fill=tk.X)

    mode_row = ttk.LabelFrame(root, text="Переключение графика (одно окно — нажмите кнопку)", padding=8)
    mode_row.pack(fill=tk.X, padx=10, pady=(4, 0))
    var_chart_mode = tk.StringVar(value="line")
    chart_mode_label_var = tk.StringVar(value=CHART_NAMES["line"])
    for label, mode in (
        ("Линейный", "line"),
        ("Столбчатый", "bar"),
        ("Точечный", "scatter"),
        ("Гистограмма", "hist"),
    ):
        ttk.Button(
            mode_row,
            text=label,
            width=14,
            command=lambda m=mode: set_chart_mode(m),
        ).pack(side=tk.LEFT, padx=5, pady=2)
    ttk.Label(mode_row, text="Активно:").pack(side=tk.LEFT, padx=(16, 4))
    ttk.Label(mode_row, textvariable=chart_mode_label_var, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

    plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
    plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
    fig = Figure(figsize=(9, 5.5), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    toolbar = NavigationToolbar2Tk(canvas, plot_frame)
    toolbar.update()
    toolbar.pack(side=tk.TOP, fill=tk.X)

    ctrl = ttk.LabelFrame(root, text="Фильтры (действуют на все графики)", padding=8)
    ctrl.pack(fill=tk.X, padx=10, pady=4)
    var_bot = tk.StringVar(value="все боты")
    bot_ids = sorted(df_work["bot_id"].unique().astype(int).tolist()) if df_work is not None else []
    ttk.Label(ctrl, text="bot_id:").grid(row=0, column=0, sticky="w")
    bot_box_widget = ttk.Combobox(ctrl, textvariable=var_bot, values=["все боты"] + [str(b) for b in bot_ids], width=12, state="readonly")
    bot_box_widget.grid(row=0, column=1, padx=4)
    bot_box = bot_box_widget
    var_succ_min = tk.DoubleVar(value=0.0)
    succ_label_var = tk.StringVar(value="0.00")
    ttk.Label(ctrl, text="succ ≥").grid(row=0, column=2, padx=(12, 0), sticky="w")
    succ_scale = tk.Scale(
        ctrl,
        from_=0.0,
        to=1.0,
        resolution=0.01,
        orient=tk.HORIZONTAL,
        length=220,
        showvalue=0,
        variable=var_succ_min,
        command=_on_succ_slider,
        tickinterval=0.1,
    )
    succ_scale.grid(row=0, column=3, padx=4, sticky="ew")
    ttk.Label(ctrl, textvariable=succ_label_var, width=5).grid(row=0, column=4, padx=(2, 8))
    var_agg = tk.StringVar(value="mean")

    def _on_agg_change() -> None:
        if current_chart == "bar":
            _redraw_current_chart()
            n = len(get_filtered_slice())
            agg_show = AGG_LABELS.get(var_agg.get(), var_agg.get())
            _set_status(f"Столбчатый | agg={agg_show} | строк: {n:,}")

    agg_row = ttk.Frame(ctrl)
    agg_row.grid(row=0, column=5, columnspan=5, sticky="w", padx=(4, 0))
    ttk.Label(agg_row, text="Агрегация (столбцы):").pack(side=tk.LEFT, padx=(0, 6))
    for mode in AGG_MODES:
        ttk.Radiobutton(
            agg_row,
            text=AGG_LABELS.get(mode, mode),
            variable=var_agg,
            value=mode,
            command=_on_agg_change,
        ).pack(side=tk.LEFT, padx=4)
    var_smooth = tk.BooleanVar(value=True)

    def _on_smooth_toggle() -> None:
        if current_chart == "line":
            _on_filter_change()

    ttk.Checkbutton(ctrl, text=f"Сглаживание lat (k={ROLLING_K})", variable=var_smooth, command=_on_smooth_toggle).grid(
        row=1, column=0, columnspan=3, sticky="w", pady=4
    )

    var_hour = tk.StringVar(value="все")
    var_succ_band_f = tk.StringVar(value="все")
    var_fallback = tk.StringVar(value="все")
    ttk.Label(ctrl, text="Час:").grid(row=2, column=0, sticky="w")
    cb_hour = ttk.Combobox(
        ctrl,
        textvariable=var_hour,
        values=["все", "ночь", "утро", "день", "вечер"],
        width=10,
        state="readonly",
    )
    cb_hour.grid(row=2, column=1, padx=4, sticky="w")
    ttk.Label(ctrl, text="succ_band:").grid(row=2, column=2, padx=(8, 0), sticky="w")
    cb_sb = ttk.Combobox(
        ctrl,
        textvariable=var_succ_band_f,
        values=["все", "низкая", "средняя", "высокая"],
        width=10,
        state="readonly",
    )
    cb_sb.grid(row=2, column=3, padx=4, sticky="w")
    ttk.Label(ctrl, text="fallback (fall>0):").grid(row=2, column=4, padx=(8, 0), sticky="w")
    cb_fb = ttk.Combobox(
        ctrl,
        textvariable=var_fallback,
        values=["все", "есть_fallback", "нет_fallback"],
        width=14,
        state="readonly",
    )
    cb_fb.grid(row=2, column=5, padx=4, sticky="w")
    for cb in (cb_hour, cb_sb, cb_fb, bot_box_widget):
        cb.bind("<<ComboboxSelected>>", lambda _e: _on_filter_change())

    scatter_box = ttk.LabelFrame(ctrl, text="Оси точечного / колонка гистограммы (после выбора кнопки графика)", padding=4)
    scatter_box.grid(row=3, column=0, columnspan=8, sticky="ew", pady=(6, 0))
    var_scatter_x = tk.StringVar(value="lat")
    var_scatter_y = tk.StringVar(value="succ")
    var_scatter_hue = tk.StringVar(value="succ_band")
    ttk.Label(scatter_box, text="X:").pack(side=tk.LEFT)
    ttk.Combobox(scatter_box, textvariable=var_scatter_x, values=list(SCATTER_COLS), width=10, state="readonly").pack(
        side=tk.LEFT, padx=4
    )
    ttk.Label(scatter_box, text="Y:").pack(side=tk.LEFT)
    ttk.Combobox(scatter_box, textvariable=var_scatter_y, values=list(SCATTER_COLS), width=10, state="readonly").pack(
        side=tk.LEFT, padx=4
    )
    ttk.Label(scatter_box, text="Цвет:").pack(side=tk.LEFT)
    ttk.Combobox(
        scatter_box,
        textvariable=var_scatter_hue,
        values=["succ_band", "bot_tier", "hour_band", "fallback_flag", "нет"],
        width=12,
        state="readonly",
    ).pack(side=tk.LEFT, padx=4)

    var_hist_col = tk.StringVar(value="lat")
    ttk.Label(scatter_box, text="| Гистограмма:").pack(side=tk.LEFT, padx=(12, 0))
    ttk.Combobox(scatter_box, textvariable=var_hist_col, values=list(NUMERIC_COLS), width=12, state="readonly").pack(
        side=tk.LEFT, padx=4
    )

    for v in (var_hour, var_succ_band_f, var_fallback, var_bot, var_agg):
        v.trace_add("write", _on_filter_change)
    for v in (var_scatter_x, var_scatter_y, var_scatter_hue, var_hist_col):
        v.trace_add("write", _on_chart_option_change)
    ctrl.columnconfigure(3, weight=1)

    btn_row = ttk.Frame(root, padding=6)
    btn_row.pack(fill=tk.X)
    ttk.Button(btn_row, text="Обновить данные", command=refresh_data).pack(side=tk.LEFT, padx=12)
    ttk.Button(btn_row, text="Открыть CSV…", command=open_csv_file).pack(side=tk.LEFT, padx=3)
    ttk.Button(btn_row, text="Экспорт", command=export_plot).pack(side=tk.RIGHT, padx=3)
    status_var = tk.StringVar(value="Готово")
    ttk.Label(root, textvariable=status_var, padding=4).pack(fill=tk.X)
    set_chart_mode("line")


def main() -> None:
    global df_raw, df_work
    ensure_data_csv()
    try:
        df_raw = load_data(resolve_csv_path())
        df_work = preprocess_data()
    except Exception as e:
        err = tk.Tk()
        err.withdraw()
        messagebox.showerror("Загрузка", str(e))
        err.destroy()
        return
    build_gui()
    if root is not None:
        root.mainloop()


if __name__ == "__main__":
    main()
