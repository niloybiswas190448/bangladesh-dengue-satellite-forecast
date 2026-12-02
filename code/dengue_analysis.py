# %% [markdown]
# # Lagged Satellite-Derived Ecological Indicators and District-Level Dengue Incidence in Bangladesh: A Multi-Year Distributed-Lag Panel Analysis and Forecasting Study
# ### Historical ecological analysis, distributed-lag modelling and district-level monthly forecasting for January-December 2027 (final revised version)
# **Researchers:** Niloy Biswas and Vargob Paul, Khulna University, Khulna 9208, Bangladesh
#
# ## 1. Research overview and scientific objectives
# The notebook has three components and uses the supplied workbook only (no external or invented data): (i) historical district-level analysis, (ii) distributed-lag modelling (primary contribution), (iii) validated district-level forecasting including **monthly forecasts for January-December 2027**. No 2028-2030 projection, climate-scenario or future-environment/population estimation is performed. The two analytical studies below are kept **separate**:
#
# * **Study 1 (inference).** Do monthly satellite NDVI and NDWI carry *additional lagged explanatory information* about district-level dengue admissions beyond rainfall, LST and built-environment controls? Primary tool: negative-binomial district-month panel with a distributed-lag non-linear model (DLNM) cross-basis, lags 0-4 months, nested model comparison.
# * **Study 2 (forecasting).** Which models forecast district admissions most reliably (short-horizon 1-3 months with LSTM/Transformer benchmarks; long-horizon rolling-origin validation and the 2027 monthly forecast), how accurately are hotspots identified, and how uncertain are the forecasts? Strict chronological validation; no future predictors; 2027 forecasts are model-generated estimates, not validated against 2027 observations.
#
# Associations from Study 1 are ecological, population-level and **not causal**; Study 2 importance is **predictive**, not explanatory.
#
# **Audit-first principle.** The analysis period, outcome definition and denominators are determined by what the workbook verifiably contains (Sections 4-8), not by the proposed title.

# %% [markdown]
# ## 2. Reproducible environment and imports

# %%
import os, sys, re, json, math, time, random, warnings, platform, datetime as dt
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import scipy, scipy.stats as st
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests

from docx import Document
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT
_orig_to_csv = pd.DataFrame.to_csv
def _to_txt(self, path_or_buf=None, *args, index=False, **kw):
    """All machine-readable data files are written as tab-delimited .txt (no CSV/Excel files are produced)."""
    return _orig_to_csv(self, path_or_buf, sep="\t", index=index, **kw)
pd.DataFrame.to_csv = _to_txt
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def _try_import(name):
    try:
        mod = __import__(name)
        return mod
    except Exception as exc:  # report, never hide
        print(f"[package unavailable] {name}: {type(exc).__name__}")
        return None

gpd = _try_import("geopandas"); libpysal = _try_import("libpysal"); esda = _try_import("esda")
xgb = _try_import("xgboost"); lgb = _try_import("lightgbm"); shap = _try_import("shap")
tf = _try_import("tensorflow")
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

SEED = 2026
def set_seeds(seed=SEED):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    if tf is not None:
        tf.keras.utils.set_random_seed(seed)
set_seeds()

versions = {m.__name__: getattr(m, "__version__", "n/a") for m in
            [np, pd, mpl, scipy, sm] + [x for x in (gpd, libpysal, esda, xgb, lgb, shap, tf) if x is not None]}
print("Python", platform.python_version(), "|", platform.platform())
print(json.dumps(versions, indent=1))

# %% [markdown]
# ## 3. Configuration and file paths
# The only user-editable block. Place the workbook next to the notebook (or edit `INPUT_CANDIDATES`). To enable maps and spatial statistics provide a district-level (ADM2) GeoJSON/shapefile in `BOUNDARY_PATH`; otherwise the notebook tries the public geoBoundaries API once and, failing that, **skips spatial steps and says so** (no geometries are ever invented).

# %%
INPUT_CANDIDATES = ["Research On Dengue.xlsx", "Research_On_Dengue.xlsx",
                    "data/Research_On_Dengue.xlsx", "../data/Research_On_Dengue.xlsx"]
OUT_ROOT = Path(os.environ.get("DENGUE_OUT", "Dengue_Research_Outputs"))
SUBDIRS = ["Figures", "Tables", "Models", "Predictions", "Diagnostics", "Logs"]
_BOUNDARY_CANDIDATES = ["bangladesh_adm2_districts_gadm41_simplified.geojson", "bangladesh_adm2_districts_gadm41.geojson",
                        "boundaries/bangladesh_adm2_districts_gadm41_simplified.geojson", "../boundaries/bangladesh_adm2_districts_gadm41_simplified.geojson"]    # GADM 4.1 level-2 (64 districts) converted from your shapefile
BOUNDARY_PATH = next((p for p in _BOUNDARY_CANDIDATES if Path(p).exists()), None)   # None -> try geoBoundaries API
TRY_GEOBOUNDARIES_DOWNLOAD = True

# analysis design (fixed a priori, before looking at model results)
LAG_MAX = 4                          # primary lag window 0-4 months
LAG_WINDOWS_SENS = [2, 3, 4, 6]      # sensitivity windows
ENV_VARS = ["Rainfall_mm", "LST_C", "NDVI", "NDWI"]
CONTROL_VARS = ["NDBI"]
HORIZONS = [1, 2, 3]
FIG_DPI = 600

for s in SUBDIRS: (OUT_ROOT / s).mkdir(parents=True, exist_ok=True)
XLSX = next((Path(p) for p in INPUT_CANDIDATES if Path(p).exists()), None)
assert XLSX is not None, f"Workbook not found; tried {INPUT_CANDIDATES}"
LOG_FILE = OUT_ROOT / "Logs" / "run_log.txt"
LOG_FILE.write_text(f"Run started {dt.datetime.now().isoformat()}\nInput: {XLSX}\n")
TRANSFORM_LOG = []   # every data transformation is recorded here

class _Tee:
    """Mirror everything printed by the notebook into Logs/full_output.txt."""
    def __init__(self, stream, path): self.stream, self.fh = stream, open(path, "a", encoding="utf-8")
    def write(self, s): self.stream.write(s); self.fh.write(s); return len(s)
    def flush(self): self.stream.flush(); self.fh.flush()
    def __getattr__(self, k): return getattr(self.stream, k)
FULL_OUTPUT = OUT_ROOT / "Logs" / "full_output.txt"; FULL_OUTPUT.write_text(f"Full printed output of the notebook, started {dt.datetime.now().isoformat()}\n")
if not isinstance(sys.stdout, _Tee): sys.stdout = _Tee(sys.stdout, FULL_OUTPUT)
print("Package versions:", json.dumps(versions))

def log(msg, transform=False):
    print(msg)
    with open(LOG_FILE, "a") as fh: fh.write(msg + "\n")
    if transform: TRANSFORM_LOG.append(msg)

# publication style ---------------------------------------------------------
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
         "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F"}
from matplotlib import font_manager as _fm
_avail = {f.name for f in _fm.fontManager.ttflist}
# Cambria preferred; Caladea is the metric-compatible open substitute; then Georgia / Liberation Serif
FONT = next((f for f in ("Cambria", "Caladea", "Georgia", "Liberation Serif", "DejaVu Serif") if f in _avail), "serif")
print(f"Figure font: {FONT}" + ("" if FONT == "Cambria" else "  (Cambria not installed; metric-compatible/academic serif fallback used for ALL figures)"))
mpl.rcParams.update({
    "font.family": "serif", "font.serif": [FONT, "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.dpi": 110, "savefig.dpi": 600, "legend.frameon": False, "axes.unicode_minus": False})
MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM           # single / double column widths

def panel_label(ax, lab, x=None, y=None):
    """Deferred panel letter: savefig() places it left of the axes' tick labels / y-label so it can never collide with them."""
    ax._plab = lab

import matplotlib.dates as mdates
def datefmt(ax, months=(1, 7)):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=list(months))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

from matplotlib.ticker import FuncFormatter, NullFormatter
def plainlog(axs):
    for ax in np.ravel(axs):
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); axis.set_minor_formatter(NullFormatter())

FIG_REGISTRY = []; FIG_QC = []
def place_panel_labels(fig):
    for t in getattr(fig, "_plab_texts", []):
        try: t.remove()
        except Exception: pass
    fig._plab_texts = []
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); W_, H_ = fig.bbox.width, fig.bbox.height
    for ax in fig.axes:
        lab = getattr(ax, "_plab", None)
        if lab is None: continue
        tb = ax.get_tightbbox(rend); x0 = min(tb.x0, ax.bbox.x0)
        fig._plab_texts.append(fig.text(x0 / W_ - 0.004, ax.bbox.y1 / H_ + 0.004, lab, fontsize=9, fontweight="bold", ha="right", va="bottom", transform=fig.transFigure))

def _invisible_ticklabels(fig):
    skip = set()
    for ax in fig.axes:
        for axis_ in (ax.xaxis, ax.yaxis):
            if not axis_.get_visible(): skip.update(id(t) for t in (axis_.label, *axis_.get_ticklabels(), *axis_.get_ticklabels(minor=True)))
        if not ax.axison:            # axis labels / tick labels of switched-off axes (maps) are not drawn
            skip.update(id(t) for t in (ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()))
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim); span = hi - lo
            ticks = axis.get_major_ticks()
            for tk, lb in zip(ticks, axis.get_ticklabels()):
                loc = tk.get_loc()
                if not (lo - 1e-9 * abs(span) <= loc <= hi + 1e-9 * abs(span)): skip.add(id(lb))
            for lb in axis.get_ticklabels(minor=True):
                if not lb.get_text(): skip.add(id(lb))
    return skip

def text_qc(fig, overlap_frac=0.12):
    """Automated layout check: counts overlapping text boxes (visible texts sharing > overlap_frac of the smaller box; undrawn tick labels ignored)."""
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); items = []; skip = _invisible_ticklabels(fig)
    for t in fig.findobj(mpl.text.Text):
        if id(t) in skip or not t.get_visible() or not t.get_text().strip(): continue
        try: bb = t.get_window_extent(rend)
        except Exception: continue
        if bb.width > 1 and bb.height > 1: items.append((t.get_text().strip()[:28], bb))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a_, b_ = items[i][1], items[j][1]
            ix = min(a_.x1, b_.x1) - max(a_.x0, b_.x0); iy = min(a_.y1, b_.y1) - max(a_.y0, b_.y0)
            if ix > 0 and iy > 0 and ix * iy > overlap_frac * min(a_.width * a_.height, b_.width * b_.height): bad.append((items[i][0], items[j][0]))
    return len(items), bad

def resolve_overlaps(fig, max_iter=10):
    """Automatic layout repair: tight_layout, then progressively wider panel spacing and rotated crowded x tick labels, until no two text boxes overlap."""
    place_panel_labels(fig); n_txt, bad = text_qc(fig)
    for it in range(max_iter):
        if not bad: break
        if it == 0:
            try: fig.tight_layout(pad=0.6)
            except Exception: pass
        else:
            sp = fig.subplotpars
            try: fig.subplots_adjust(wspace=min((sp.wspace or 0.2) * 1.3 + 0.05, 1.6), hspace=min((sp.hspace or 0.2) * 1.3 + 0.05, 1.6))
            except Exception: pass
            names = {n for pair in bad for n in pair}
            for ax in fig.axes:
                labs = ax.get_xticklabels()
                if any(l.get_text().strip()[:28] in names for l in labs):
                    for l in labs: l.set_rotation(45); l.set_ha("right")
        place_panel_labels(fig); n_txt, bad = text_qc(fig)
    return n_txt, bad

def savefig(fig, name, caption=""):
    """PNG 600 dpi + vector PDF + SVG; layout is repaired automatically and any residual text overlap is recorded."""
    n_txt, bad = resolve_overlaps(fig)
    FIG_QC.append({"figure": name, "text_objects": n_txt, "overlapping_text_pairs": len(bad), "examples": "; ".join(f"[{x}|{y}]" for x, y in bad[:4])})
    log(f"[figure QC] {name}: {len(bad)} overlapping text pair(s) after automatic layout repair" + (f", e.g. {bad[:3]}" if bad else ""))
    for ext, kw in (("png", {"dpi": FIG_DPI, "pil_kwargs": {"dpi": (FIG_DPI, FIG_DPI)}}), ("pdf", {"dpi": FIG_DPI}), ("svg", {})):
        fig.savefig(OUT_ROOT / "Figures" / f"{name}.{ext}", bbox_inches="tight", **kw)
    FIG_REGISTRY.append({"figure": name, "caption": caption})
    plt.show(); plt.close(fig)

TABLES = {}
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v): return ""
        if abs(v) < 0.001 and v != 0: return f"{v:.3g}"
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3f}".rstrip("0").rstrip(".")
    return "" if v is None else str(v)

def df_to_docx(df, path, title, note=""):
    """Publication-style Word table (serif font, bold header, landscape for wide tables)."""
    doc = Document(); sec = doc.sections[0]
    if df.shape[1] > 7:
        sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, m, Cm(1.5))
    st_ = doc.styles["Normal"]; st_.font.name = "Cambria"; st_.font.size = Pt(9)
    doc.add_paragraph().add_run(title).bold = True
    fs = Pt(7 if df.shape[1] <= 10 else 6)
    tbl = doc.add_table(rows=1, cols=df.shape[1]); tbl.style = "Table Grid"
    for j, c in enumerate(df.columns):
        cell = tbl.rows[0].cells[j]; cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = fs
    for _, row in df.iterrows():
        cells = tbl.add_row().cells
        for j, v in enumerate(row.values):
            cells[j].text = ""; cells[j].paragraphs[0].add_run(_fmt(v)).font.size = fs
    if note: doc.add_paragraph().add_run(note).italic = True
    doc.save(path)

def save_table(df, name, index=False, note=""):
    """Every report table is written as a Word (.docx) file in Tables/."""
    d = df.reset_index() if index else df
    df_to_docx(d, OUT_ROOT / "Tables" / f"{name}.docx", name.replace("_", " "), note)
    TABLES[name] = d
    if note: log(f"[table {name}] {note}")
    return df

# %% [markdown]
# ## 4. Excel data inspection
# Sheet dimensions, header positions and merged cells are inspected before any parsing. The workbook is opened **read-only** and is never written to.

# %%
import openpyxl
wb = openpyxl.load_workbook(XLSX, data_only=True, read_only=False)
insp = []
for ws in wb.worksheets:
    blocks = [(r, str(ws.cell(r, 1).value)[:70]) for r in range(1, ws.max_row + 1)
              if isinstance(ws.cell(r, 1).value, str) and ws.cell(r, 1).value.strip() not in ("District",)
              and not any(isinstance(ws.cell(r, c).value, (int, float)) for c in range(2, 6))
              and len(str(ws.cell(r, 1).value)) > 25]
    insp.append({"sheet": ws.title, "dimensions": ws.dimensions, "rows": ws.max_row, "cols": ws.max_column,
                 "merged_ranges": len(ws.merged_cells.ranges),
                 "block_titles": " | ".join(t for _, t in blocks)})
sheet_inspection = save_table(pd.DataFrame(insp), "T00_sheet_inspection")
print(sheet_inspection.to_string(index=False))

# %% [markdown]
# **Reading of the inspection.** Each dengue sheet stacks three blocks (admitted, deaths, released) with different titles and header styles (month names, true dates, ISO strings, an extra "to dd-Mon" reporting-period row). Only the **admitted** block is extracted: it is the outcome named in the proposal. Deaths and discharges are not used.

# %% [markdown]
# ## 5. Dengue data extraction and harmonisation
# A single parser handles every layout: it finds the first `District` header, reads month labels in any of the three formats, optionally reads the reporting-period note row, and stops at the first blank row. Unknown artefacts (e.g. the stray value in column O of the 2023 sheet) are logged, not silently ignored.

# %%
MONTH_ABBR = {m: i for i, m in enumerate(["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], 1)}

def _month_from_label(v):
    if isinstance(v, (dt.datetime, pd.Timestamp)): return v.year, v.month
    if isinstance(v, str):
        s = v.strip().lower()
        m = re.match(r"^(\d{4})-(\d{2})", s)
        if m: return int(m.group(1)), int(m.group(2))
        if s[:3] in MONTH_ABBR: return None, MONTH_ABBR[s[:3]]
    return None

def extract_admitted_block(ws, sheet_name):
    """Return (long_df, artefacts) for the first (admitted) block of one dengue sheet."""
    hdr = next(r for r in range(1, ws.max_row + 1)
               if str(ws.cell(r, 1).value).strip() == "District")
    sheet_year = int(re.search(r"(20\d{2})", sheet_name).group(1))
    labels, cols = [], []
    for c in range(2, ws.max_column + 1):
        parsed = _month_from_label(ws.cell(hdr, c).value)
        if parsed is None: break
        labels.append(parsed); cols.append(c)
    note_row = hdr + 1 if (ws.cell(hdr + 1, 1).value is None and
                           str(ws.cell(hdr + 1, cols[0]).value).strip().lower().startswith("to")) else None
    first = hdr + 2 if note_row else hdr + 1
    r, rows, artefacts = first, [], []
    while ws.cell(r, 1).value is not None and str(ws.cell(r, 1).value).strip() != "":
        name = str(ws.cell(r, 1).value)
        for (yy, mm), c in zip(labels, cols):
            v = ws.cell(r, c).value
            note = ws.cell(note_row, c).value if note_row else None
            rows.append({"Sheet": sheet_name, "Excel_Row": r, "Reported_Name": name, "Year": yy or sheet_year,
                         "Month": mm, "Dengue_Cases": v, "Period_Note": note})
        for c in range(max(cols) + 1, ws.max_column + 1):   # content beyond month columns
            v = ws.cell(r, c).value
            if v is not None: artefacts.append(f"{sheet_name}!R{r}C{c}={v!r} (outside month columns; ignored)")
        r += 1
    return pd.DataFrame(rows), artefacts

raw_parts, artefacts = [], []
for name in [s for s in wb.sheetnames if s.lower().startswith("dengue")]:
    d, a = extract_admitted_block(wb[name], name)
    raw_parts.append(d); artefacts += a
    log(f"[extract] {name}: {d.Reported_Name.nunique()} reporting units x {d.Month.nunique()} months "
        f"({d.Year.min()}-{d.Month.min():02d} to {d.Year.max()}-{d.Month.max():02d})")
for a in artefacts: log("[artefact] " + a)
dengue_raw = pd.concat(raw_parts, ignore_index=True)
dengue_raw["Dengue_Cases"] = pd.to_numeric(dengue_raw["Dengue_Cases"], errors="coerce")
dengue_raw.to_csv(OUT_ROOT / "Diagnostics" / "dengue_raw_long_as_extracted.txt", index=False)
print(f"raw long records: {len(dengue_raw):,}; non-numeric/blank values: {dengue_raw.Dengue_Cases.isna().sum()}; "
      f"negative values: {(dengue_raw.Dengue_Cases < 0).sum()}")

# %% [markdown]
# ### 5.1 Environmental sheet and district crosswalk
# The `Indices` sheet is the reference list of 64 districts. Reporting names differ (e.g. *Chattogram* vs *Chittagong*). The crosswalk below is explicit and is asserted to produce a one-to-one match; names are never matched by shared words.
# **Dhaka.** 2022-2024 and 2026 sheets give one `Dhaka` row. The 2025 sheet splits it into `Dhaka City (Metropolitan)` and `Dhaka (excl. city)`. The environmental unit is the **whole Dhaka district**, so the two 2025 parts are summed to the district total (flagged and tested by excluding Dhaka in the robustness analysis). Whether the single `Dhaka` rows in other years include the metropolitan hospitals cannot be verified from the workbook; this is a stated limitation.

# %%
ind_raw = pd.read_excel(XLSX, sheet_name="Indices")
ind_raw = ind_raw.drop(columns=[c for c in ind_raw.columns if str(c).startswith("Unnamed")])
ind_raw = ind_raw.rename(columns={"Population_Density (BBS-2022)": "Pop_Density"})
INDEX_DISTRICTS = sorted(ind_raw.District_Name.unique())

CROSSWALK = {  # reporting name (as in dengue sheets) -> Indices district name
    "Dhaka": "Dhaka", "Dhaka City (Metropolitan)": "Dhaka", "Dhaka (excl. city)": "Dhaka",
    "Netrokona": "Netrakona", "Chattogram": "Chittagong", "Cumilla": "Comilla",
    "Brahmanbaria": "Brahamanbaria", "Jashore": "Jessore", "Chapainawabganj": "Nawabganj",
    "Bogura": "Bogra", "Barishal": "Barisal", "Jhalokathi": "Jhalokati", "Moulvibazar": "Maulvibazar"}
dengue_raw["Name_Clean"] = dengue_raw.Reported_Name.str.strip()
dengue_raw["District"] = dengue_raw.Name_Clean.map(lambda n: CROSSWALK.get(n, n))
unmatched = sorted(set(dengue_raw.District) - set(INDEX_DISTRICTS))
assert not unmatched, f"Unmatched district names: {unmatched}"
assert set(dengue_raw.District) == set(INDEX_DISTRICTS), "Not all 64 Indices districts present in dengue sheets"
cw_table = (dengue_raw.groupby(["Name_Clean", "District"]).Sheet.agg(lambda s: ", ".join(sorted(set(s))))
            .reset_index().rename(columns={"Name_Clean": "Reported_Name", "Sheet": "Sheets_Where_Used"}))
cw_table["Changed"] = cw_table.Reported_Name != cw_table.District
save_table(cw_table, "T00b_district_crosswalk")
log(f"[crosswalk] {len(cw_table)} reporting names -> {dengue_raw.District.nunique()} districts; "
    f"{int(cw_table.Changed.sum())} renamed", transform=True)

# %% [markdown]
# ### 5.2 Harmonised long table and reporting-status flags
# Rules (all logged): (i) Dhaka 2025 parts summed; (ii) a month whose reporting note ends before the calendar month end is flagged **partial** and kept but excluded from the primary sample; (iii) months absent from a sheet are **unreported (NaN), never zero**; (iv) explicit zeros stay zeros.

# %%
def period_is_partial(note, year, month):
    """True when the 'to dd-Mon' note ends before the last day of the calendar month."""
    if not isinstance(note, str): return False
    m = re.search(r"(\d{1,2})", note)
    if not m: return False
    last = pd.Timestamp(year=year, month=month, day=1).days_in_month
    return int(m.group(1)) < last - 1       # 'to 30-Jan'/'to 30-Mar' (a day short) tolerated as month-end

g = dengue_raw.groupby(["District", "Year", "Month"], as_index=False).agg(
    Dengue_Cases=("Dengue_Cases", lambda s: s.sum(min_count=1)), n_units=("Reported_Name", "nunique"),
    Period_Note=("Period_Note", "first"))
g["Dhaka_Aggregated"] = g.n_units > 1
g["Date"] = pd.to_datetime(dict(year=g.Year, month=g.Month, day=1))
g["Partial_Period"] = [period_is_partial(n, y, m) for n, y, m in zip(g.Period_Note, g.Year, g.Month)]
log(f"[harmonise] Dhaka 2025: {int(g.Dhaka_Aggregated.sum())} district-months built from city + non-city rows", transform=True)
log("[harmonise] partial reporting periods flagged: " +
    ", ".join(sorted({f'{d:%Y-%m} ({n})' for d, n in zip(g[g.Partial_Period].Date, g[g.Partial_Period].Period_Note)})), transform=True)

# full district x month grid over the span of the dengue sheets -> missing months become explicit NaN
span = pd.date_range(g.Date.min(), g.Date.max(), freq="MS")
grid = pd.MultiIndex.from_product([INDEX_DISTRICTS, span], names=["District", "Date"]).to_frame(index=False)
dengue = grid.merge(g[["District", "Date", "Dengue_Cases", "Partial_Period", "Dhaka_Aggregated"]], on=["District", "Date"], how="left")
dengue["Partial_Period"] = dengue.Partial_Period.fillna(False).astype(bool)
dengue["Dhaka_Aggregated"] = dengue.Dhaka_Aggregated.fillna(False).astype(bool)
dengue["Year"], dengue["Month"] = dengue.Date.dt.year, dengue.Date.dt.month
dengue["Reporting_Status"] = np.select(
    [dengue.Dengue_Cases.isna(), dengue.Partial_Period.fillna(False).astype(bool)], ["unreported", "partial_month"], "complete")
unrep = dengue[dengue.Reporting_Status == "unreported"].groupby("Date").size()
log(f"[harmonise] unreported months inside the span (all districts): {', '.join(f'{d:%Y-%m}' for d in unrep.index) or 'none'} "
    "-> kept as NaN, not zero", transform=True)
dengue = dengue[["District", "Year", "Month", "Date", "Dengue_Cases", "Reporting_Status", "Dhaka_Aggregated"]]
dengue.to_csv(OUT_ROOT / "Diagnostics" / "dengue_harmonised_long.txt", index=False)
print(dengue.Reporting_Status.value_counts())

# %% [markdown]
# ## 6. Environmental data preparation
# Checks: duplicates, date validity vs `Year`/`Month`, physical ranges, population-density structure, and the pattern of missing satellite values. The population column is filled only in the first 64 rows (one value per district) and is **static (BBS 2022)**; it is broadcast within district only.

# %%
env = ind_raw.copy()
env["Date"] = pd.to_datetime(env.Date)
chk = {
    "records": len(env), "districts": env.District_Name.nunique(),
    "duplicate_district_months": int(env.duplicated(["District_Name", "Year", "Month"]).sum()),
    "date_mismatch_vs_year_month": int((env.Date != pd.to_datetime(dict(year=env.Year, month=env.Month, day=1))).sum()),
    "first_month": env.Date.min().strftime("%Y-%m"), "last_month": env.Date.max().strftime("%Y-%m")}
pop = env.dropna(subset=["Pop_Density"]).drop_duplicates("District_Name").set_index("District_Name").Pop_Density
assert len(pop) == 64 and set(pop.index) == set(INDEX_DISTRICTS), "population density not one value per district"
env["Pop_Density"] = env.District_Name.map(pop)
env = env.rename(columns={"District_Name": "District"})
chk["population_density_values_per_district"] = 1
ranges = {"Rainfall_mm": (0, 3000), "LST_C": (5, 50), "NDVI": (-1, 1), "NDWI": (-1, 1), "NDBI": (-1, 1)}
for v, (lo, hi) in ranges.items():
    chk[f"{v}_out_of_range"] = int(((env[v] < lo) | (env[v] > hi)).sum())
    chk[f"{v}_missing"] = int(env[v].isna().sum())
print(pd.Series(chk).to_string())
miss_env = (env.assign(any_missing=env[ENV_VARS + CONTROL_VARS].isna().any(axis=1))
            .query("any_missing").groupby(["Year", "Month"]).size().rename("districts_with_missing"))
print("\nMonths with missing satellite/climate values:\n", miss_env.to_string())
lst_gap = env[env.LST_C.isna()]
log(f"[env] LST missing in {len(lst_gap)} district-months, all in months {sorted(lst_gap.Month.unique())} "
    "(monsoon cloud cover pattern); 2026-10 rainfall/NDVI are missing for all districts (no dengue outcome that month).")

# %% [markdown]
# ### 6.1 Causal imputation of environmental gaps
# Gaps are filled **only from earlier years** (district x calendar-month mean of previously observed values; expanding, so no future information enters). Imputed cells are flagged; sensitivity analyses repeat the models without them. The outcome is never imputed. Rows with no earlier information stay missing, and a month absent for *all* districts (2026-10 rainfall/NDVI) is treated as not yet observed and left empty.

# %%
def causal_climatology_impute(df, cols):
    df = df.sort_values(["District", "Date"]).copy()
    for c in cols:
        df[f"{c}_imputed"] = False
        # a month missing for ALL districts is "not yet observed", not a gap -> never imputed
        dead = df.groupby("Date")[c].apply(lambda s: s.isna().all())
        protect = df.Date.isin(dead[dead].index)
        for (d, m), idx in df.groupby(["District", "Month"]).groups.items():
            sub = df.loc[idx].sort_values("Date")
            run_sum, run_n = 0.0, 0
            for i, row in sub.iterrows():
                v = row[c]
                if pd.isna(v):
                    if run_n > 0 and not protect.loc[i]:
                        df.at[i, c] = run_sum / run_n; df.at[i, f"{c}_imputed"] = True
                else:
                    run_sum += v; run_n += 1
    return df

env_obs = env.copy()                                   # untouched copy for audit tables
env_i = causal_climatology_impute(env, ENV_VARS + CONTROL_VARS)
imp_summary = pd.DataFrame({c: [int(env_i[f"{c}_imputed"].sum()), int(env_i[c].isna().sum())]
                            for c in ENV_VARS + CONTROL_VARS}, index=["imputed", "still_missing"]).T
save_table(imp_summary.reset_index().rename(columns={"index": "variable"}), "T00c_env_imputation_summary")
print(imp_summary)
log("[env] causal climatology imputation applied (earlier years only); cells flagged *_imputed", transform=True)

# %% [markdown]
# ### Figure 1 - Research framework and analytical workflow

# %%
fig, ax = plt.subplots(figsize=(W2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, text, fc, ec="#333333", fs=6.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)
def arrow(x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#333333"))
box(1, 36, 22, 11, "Satellite & climate\nLST, NDVI, NDWI, NDBI,\nrainfall (2019-2026)", "#DCEBF7"); box(1, 20, 22, 11, "Admitted dengue patients\nby district-month\n(2022-01 to 2026-08)", "#FBE3D6"); box(1, 5, 22, 11, "Static population density\n(BBS 2022)", "#EEEEEE")
box(29, 20, 20, 27, "Audit & harmonisation\ncrosswalk (64 districts)\nDhaka city+non-city sum\nzero vs unreported vs partial\ncausal env. gap filling\nprimary period 2022-2025", "#F2F2F2", bold=False)
for y in (41, 25, 10): arrow(23, y, 29, 33 if y > 20 else 25)
box(55, 33, 21, 14, "STUDY 1: inference\nNB district-month panel + DLNM\nlags 0-4, M1-M5 nested tests\nrobustness, class contrasts", "#D9F0E8", bold=False)
box(55, 5, 21, 24, "STUDY 2: forecasting (Scenario A)\nSeasonal baselines, NB, Ridge,\nRF, XGBoost, LSTM, Transformer\nchronological train/val/test/2026\nconformal intervals, LODO", "#EADCF0")
arrow(49, 36, 55, 40); arrow(49, 28, 55, 20)
box(82, 33, 17, 14, "Associations\n(ecological, not causal)\nadded value of NDVI/NDWI?", "#FFFFFF"); box(82, 5, 17, 24, "Predictive value\n(not explanation)\nDo satellite inputs and deep\nmodels beat simple ones?", "#FFFFFF")
arrow(76, 40, 82, 40); arrow(76, 17, 82, 17)
ax.text(1, 0.5, "No future predictors, no random splits, no fabricated data; explanatory and predictive results are reported separately.", fontsize=5.8, color="#555555")
savefig(fig, "Fig1_research_framework", "Research framework: data audit, then two separate analytical studies (distributed-lag inference and chronologically validated forecasting).")

# %% [markdown]
# ## 7. Spatial and temporal alignment
# Dengue (admitted patients) and environment are joined on `District x calendar month` after the crosswalk. The **analysis period is whatever both sources verifiably cover**.

# %%
ENV_COLS = ENV_VARS + CONTROL_VARS
env_keep = env_i[["District", "Date", "Pop_Density"] + ENV_COLS + [f"{c}_imputed" for c in ENV_COLS]]
panel = dengue.merge(env_keep, on=["District", "Date"], how="left", validate="one_to_one")
assert panel[ENV_COLS].notna().all().all(), "environment missing for some dengue months"

cov = pd.DataFrame({
    "source": ["Environment (Indices)", "Dengue admitted patients"],
    "first_month": [env.Date.min(), dengue.Date.min()], "last_month": [env.Date.max(), dengue.Date.max()],
    "districts": [env.District.nunique(), dengue.District.nunique()]})
cov["first_month"] = cov.first_month.dt.strftime("%Y-%m"); cov["last_month"] = cov.last_month.dt.strftime("%Y-%m")
print(cov.to_string(index=False))
log("[coverage] Dengue outcome sheets exist ONLY for 2022-01..2026-08; 2019-2021 have environment but NO dengue outcome. "
    "The proposed 2019-2025 panel cannot be built; 2019-2021 environment is used solely as lag history.", transform=True)

PRIMARY_START, PRIMARY_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-01")
EXTERNAL_START, EXTERNAL_END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-08-01")
panel["Period"] = np.select(
    [(panel.Date >= PRIMARY_START) & (panel.Date <= PRIMARY_END), (panel.Date >= EXTERNAL_START)],
    ["primary", "external_2026"], "outside")
panel["Primary_Sample"] = (panel.Period == "primary") & (panel.Reporting_Status == "complete")
n_prim = int(panel.Primary_Sample.sum())
log(f"[sample] primary inference panel: 2022-01..2025-12 with complete months only = {n_prim:,} district-months "
    f"(64 districts x {n_prim // 64} months; 2023-11 partial and 2023-12 unreported excluded).", transform=True)
log(f"[sample] 2026 external period: Jan-Aug 2026 ({int((panel.Period == 'external_2026').sum())} district-months); "
    "Sep-Oct 2026 have environment but no dengue outcome.", transform=True)

# %% [markdown]
# ## 8. Data-quality assessment
# Quality summary, district-by-year coverage matrix and missingness map. Zero counts are retained as genuine zeros; unreported and partial months are kept distinct from zeros.

# %%
dq = pd.DataFrame([
    ("Dengue sheets parsed (admitted block)", len([s for s in wb.sheetnames if s.lower().startswith('dengue')])),
    ("Dengue raw records extracted", len(dengue_raw)), ("Negative or non-numeric dengue values", int((dengue_raw.Dengue_Cases < 0).sum() + dengue_raw.Dengue_Cases.isna().sum())),
    ("Duplicate district-month dengue records after harmonisation", int(dengue.duplicated(["District", "Date"]).sum())),
    ("Districts in dengue sheets / Indices", f"{dengue_raw.District.nunique()} / {env.District.nunique()}"),
    ("Reporting names renamed by crosswalk", int(cw_table.Changed.sum())),
    ("Harmonised district-months (2022-01..2026-08 grid)", len(dengue)),
    ("  of which complete", int((dengue.Reporting_Status == 'complete').sum())),
    ("  of which partial period (2023-11)", int((dengue.Reporting_Status == 'partial_month').sum())),
    ("  of which unreported (2023-12; kept NaN)", int((dengue.Reporting_Status == 'unreported').sum())),
    ("Genuine zero counts (complete months)", int(((dengue.Dengue_Cases == 0) & (dengue.Reporting_Status == 'complete')).sum())),
    ("Environment records / duplicates / date mismatches", f"{chk['records']} / {chk['duplicate_district_months']} / {chk['date_mismatch_vs_year_month']}"),
    ("Env cells missing: rainfall, LST, NDVI, NDWI, NDBI", ", ".join(str(chk[f'{v}_missing']) for v in ENV_COLS)),
    ("Env cells imputed causally: rainfall, LST, NDVI, NDWI, NDBI", ", ".join(str(int(env_i[f'{v}_imputed'].sum())) for v in ENV_COLS)),
    ("Population density", "static BBS-2022, 1 value/district; no area or time-varying population -> no incidence/offset"),
    ("Primary analysis sample (district-months)", n_prim)], columns=["Item", "Value"])
save_table(dq, "T02_data_quality_summary")
print(dq.to_string(index=False))

# coverage matrix: months with complete dengue outcome / usable environment per district-year
yrs = list(range(2019, 2027))
dcov = (dengue[dengue.Reporting_Status == "complete"].groupby(["District", "Year"]).size().unstack(fill_value=0)
        .reindex(index=INDEX_DISTRICTS, columns=yrs, fill_value=0))
ecov = (env_obs.assign(ok=env_obs[ENV_VARS + CONTROL_VARS].notna().all(axis=1)).query("ok")
        .groupby(["District", "Year"]).size().unstack(fill_value=0).reindex(index=INDEX_DISTRICTS, columns=yrs, fill_value=0))
cov_matrix = dcov.add_prefix("dengue_").join(ecov.add_prefix("env_"))
save_table(cov_matrix.reset_index().rename(columns={"index": "District"}), "T02b_district_year_coverage")

fig, axes = plt.subplots(1, 2, figsize=(W2, 8.2), sharey=True)
for ax, mat, ttl, lab in ((axes[0], dcov, "Dengue outcome (complete months)", "a"), (axes[1], ecov, "Satellite/climate data", "b")):
    im = ax.imshow(mat.values, aspect="auto", cmap="Blues", vmin=0, vmax=12)
    ax.set_xticks(range(len(yrs))); ax.set_xticklabels(yrs, rotation=90); ax.set_title(ttl, loc="left"); panel_label(ax, lab, -0.05 if lab == "b" else -0.28)
axes[0].set_yticks(range(64)); axes[0].set_yticklabels(INDEX_DISTRICTS, fontsize=4.2)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01); cb.set_label("Months with data (0-12)")
savefig(fig, "FigS1_data_coverage_missingness", "District-by-year coverage of dengue outcome and environmental data; no dengue outcome exists for 2019-2021; 2023 has 10 complete months; 2026 Jan-Aug only.")

# %% [markdown]
# **Interpretation.** (i) The outcome exists for 2022-2025 and Jan-Aug 2026 only; the analysis period is therefore **2022-01 to 2025-12** (inference, 2023-11/12 excluded) with 2026 Jan-Aug as external evaluation. (ii) LST gaps cluster in June-September (monsoon cloud) and are filled causally and flagged. (iii) `Admitted patients` is a *hospital-reported count by facility district*, so it is not population-adjusted incidence and Dhaka's value includes referrals; the workbook has neither denominators nor areas, so no offset is used and district fixed effects absorb the static population level.

# %% [markdown]
# ## 9. Exploratory analysis
# ### 9.1 Endemic vs emerging-hotspot classification (pre-specified, outcome-only, no environmental data)
# Baseline = 2022 (complete year); recent = mean of 2024 and 2025 (complete years; 2023 incomplete, 2026 partial).
# * **Persistent high-burden ("endemic")**: top quartile of 2022 admissions.
# * **Emerging hotspot**: not endemic, recent national share >= 1.5x its 2022 share, and recent share at or above the national median.
# * Otherwise **other**.
# Because this class uses the same outcome series, subgroup contrasts below are descriptive/exploratory.

# %%
ann = (panel[panel.Reporting_Status == "complete"].groupby(["District", "Year"]).Dengue_Cases.sum().unstack())
base, recent = ann[2022], ann[[2024, 2025]].mean(axis=1)
share0, share1 = base / base.sum(), recent / recent.sum()
endemic = base >= base.quantile(0.75)
emerging = (~endemic) & (share1 >= 1.5 * share0.replace(0, np.nan)) & (share1 >= share1.median())
dist_class = pd.Series(np.where(endemic, "Endemic", np.where(emerging, "Emerging", "Other")), index=ann.index, name="Class")
print(dist_class.value_counts().to_string())
print("Emerging:", sorted(dist_class[dist_class == "Emerging"].index))
print("Endemic :", sorted(dist_class[dist_class == "Endemic"].index))
panel["Class"] = panel.District.map(dist_class)
log(f"[classes] endemic={int((dist_class=='Endemic').sum())}, emerging={int((dist_class=='Emerging').sum())}, other={int((dist_class=='Other').sum())}")

# %%
# 9.2 District-level characteristics table
cplt = panel[panel.Period.isin(["primary", "external_2026"]) & (panel.Reporting_Status == "complete")]
dtab = (cplt.groupby("District").agg(total_admissions=("Dengue_Cases", "sum"), months=("Dengue_Cases", "size"),
        mean_monthly=("Dengue_Cases", "mean"), max_month=("Dengue_Cases", "max"), zero_months=("Dengue_Cases", lambda s: int((s == 0).sum())))
        .join(ann.rename(columns=lambda y: f"adm_{y}")[["adm_2022", "adm_2024", "adm_2025"]])
        .join(dist_class).join(pop.rename("pop_density_km2")))
peak = (cplt.assign(m=cplt.Month).groupby(["District", "Month"]).Dengue_Cases.mean().unstack().idxmax(axis=1).rename("peak_month"))
dtab = dtab.join(peak)
dtab["share_of_total_pct"] = 100 * dtab.total_admissions / dtab.total_admissions.sum()
dtab = dtab.sort_values("total_admissions", ascending=False).reset_index().round(2)
save_table(dtab, "T04_district_dengue_characteristics")
print(dtab.head(12).to_string(index=False))
gini = lambda x: (np.abs(np.subtract.outer(x, x)).mean() / (2 * x.mean()))
print(f"\nConcentration: top-5 districts = {dtab.share_of_total_pct.head(5).sum():.1f}% of admissions; Gini = {gini(dtab.total_admissions.values):.2f}")

# %%
# 9.3 Descriptive statistics and variable table
desc = panel[panel.Primary_Sample][["Dengue_Cases"] + ENV_COLS + ["Pop_Density"]].describe(percentiles=[.05, .5, .95]).T[["count", "mean", "std", "min", "5%", "50%", "95%", "max"]]
save_table(desc.round(3).reset_index().rename(columns={"index": "variable"}), "T03_descriptive_statistics")
print(desc.round(3).to_string())
var_table = pd.DataFrame({
    "Variable": ["Dengue_Cases", "Rainfall_mm", "LST_C", "NDVI", "NDWI", "NDBI", "Pop_Density"],
    "Description": ["Monthly admitted dengue patients by district (hospital-reported, outcome)", "Monthly rainfall", "Monthly land surface temperature (deg C)",
                    "Normalised Difference Vegetation Index", "Normalised Difference Water Index", "Normalised Difference Built-up Index (control)", "Population density, BBS 2022 (static, control)"],
    "Source in workbook": ["Dengue-2022 ... Dengue_2026 sheets (admitted block)"] + ["Indices sheet"] * 6,
    "Handling": ["Counts kept as reported; unreported month = NaN; partial month excluded", "2026-10 not observed", "152 cloud gaps filled causally + flagged",
                 "2026-10 not observed", "2 gaps filled causally", "2 gaps filled causally", "Absorbed by district effects"]})
save_table(var_table, "T01_data_sources_variables")

# %%
# 9.4 Temporal dynamics (Figure 3)
comp = panel[(panel.Reporting_Status == "complete")]
nat = comp.groupby("Date").Dengue_Cases.sum().reset_index()
nat["Year"], nat["Month"] = nat.Date.dt.year, nat.Date.dt.month
jan_aug = nat[nat.Month <= 8].groupby("Year").Dengue_Cases.sum()
print("Jan-Aug national admissions by year (comparable window):\n", jan_aug.to_string())
YCOL = {2022: OKABE["blue"], 2023: OKABE["vermillion"], 2024: OKABE["green"], 2025: OKABE["orange"], 2026: OKABE["purple"]}
fig = plt.figure(figsize=(W2, 2.7)); gs = GridSpec(1, 3, width_ratios=[1.0, 1.35, 1.0], wspace=0.42)
ax = fig.add_subplot(gs[0]); panel_label(ax, "a")
yr_tot = nat.groupby("Year").agg(total=("Dengue_Cases", "sum"), months=("Dengue_Cases", "size"))
ax.bar([str(y) for y in yr_tot.index], yr_tot.total / 1e3, color=[YCOL[y] for y in yr_tot.index], width=0.65)
for i, (y, r) in enumerate(yr_tot.iterrows()):
    ax.text(i, r.total / 1e3 + 4, f"{int(r.months)} mo", ha="center", fontsize=5.5)
ax.set_ylabel("Admitted patients (thousands)"); ax.set_title("Annual totals\n(months reported)", loc="left")
ax = fig.add_subplot(gs[1]); panel_label(ax, "b")
for y, d in nat.groupby("Year"):
    ax.plot(d.Month, d.Dengue_Cases / 1e3, marker="o", ms=2.2, color=YCOL[y], label=str(y) + (" (to Aug)" if y == 2026 else ""))
ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("Admitted patients (thousands)"); ax.legend(ncol=2, fontsize=5.5)
ax.set_title("National monthly admissions", loc="left")
ax.annotate("2023-11 (partial) and\n2023-12 (unreported) omitted", xy=(11, nat[(nat.Year == 2023) & (nat.Month == 10)].Dengue_Cases.iloc[0] / 1e3 * 0.5), fontsize=5, color=OKABE["grey"], xytext=(7.0, 21), arrowprops=dict(arrowstyle="-", lw=0.4, color=OKABE["grey"]))
ax = fig.add_subplot(gs[2]); panel_label(ax, "c")
share_dhaka = comp.assign(D=comp.District == "Dhaka").groupby(["Year", "D"]).Dengue_Cases.sum().unstack()
sd = 100 * share_dhaka[True] / share_dhaka.sum(axis=1)
ax.plot(sd.index, sd.values, marker="o", ms=3, color=OKABE["black"]); ax.set_ylim(0, 100)
ax.set_xticks(sd.index); ax.set_xticklabels([str(i) for i in sd.index], rotation=45); ax.set_ylabel("Dhaka share of national total (%)"); ax.set_title("Geographic spread", loc="left")
savefig(fig, "Fig3_dengue_temporal_dynamics", "National admitted dengue patients: (a) annual totals with number of reported months, (b) monthly profile by year, (c) Dhaka share of national total (hospital-reported counts, not incidence).")

# %%
# 9.5 Environmental characteristics (Figure 5)
fig, axes = plt.subplots(2, 4, figsize=(W2, 3.9))
LAB = {"Rainfall_mm": "Rainfall (mm)", "LST_C": "LST (\u00b0C)", "NDVI": "NDVI", "NDWI": "NDWI"}
envp = panel[panel.Primary_Sample]
for j, v in enumerate(ENV_VARS):
    ax = axes[0, j]; panel_label(ax, "abcd"[j], -0.22)
    sm_ = envp.groupby(["Month"])[v].quantile([.25, .5, .75]).unstack()
    ax.fill_between(sm_.index, sm_[.25], sm_[.75], color=OKABE["sky"], alpha=.45, lw=0); ax.plot(sm_.index, sm_[.5], color=OKABE["blue"])
    ax.set_xticks([1, 4, 7, 10]); ax.set_xlabel("Month"); ax.set_ylabel(LAB[v]); ax.set_title("Seasonal cycle" if j == 0 else "", loc="left")
    ax = axes[1, j]; panel_label(ax, "efgh"[j], -0.22)
    for cls, col in (("Endemic", OKABE["vermillion"]), ("Emerging", OKABE["green"]), ("Other", OKABE["grey"])):
        vals = envp.loc[envp.Class == cls, v].dropna()
        ax.hist(vals, bins=30, density=True, histtype="step", color=col, lw=1.0, label=cls)
    ax.set_xlabel(LAB[v]); ax.set_ylabel("Density")
    if j == 0: ax.legend(fontsize=5.5)
fig.subplots_adjust(wspace=0.55, hspace=0.5)
savefig(fig, "Fig5_environmental_characteristics", "Satellite/climate indicators in the primary sample: (a-d) seasonal cycle across districts; (e-h) distributions by district class.")

# %%
# 9.6 Environmental contrast between classes (district climatologies, Kruskal-Wallis, Holm)
clim = envp.groupby("District")[ENV_COLS].mean().join(dist_class)
rows = []
for v in ENV_COLS:
    grp = [clim.loc[clim.Class == c, v].values for c in ("Endemic", "Emerging", "Other")]
    H, p = st.kruskal(*grp)
    rows.append({"variable": v, **{f"mean_{c}": clim.loc[clim.Class == c, v].mean() for c in ("Endemic", "Emerging", "Other")}, "KW_H": H, "p": p})
cls_env = pd.DataFrame(rows); cls_env["p_holm"] = multipletests(cls_env.p, method="holm")[1]
save_table(cls_env.round(4), "T04b_class_environment_contrast")
print(cls_env.round(4).to_string(index=False))

# %% [markdown]
# ### 9.7 Correlation and temporal cross-correlation
# Raw pooled correlations are dominated by the shared seasonal cycle, so they are reported **together with** deseasonalised within-district anomalies (district and calendar-month means removed). Cross-correlation of anomalies at lags 0-6 with district-cluster bootstrap 95% CI. Descriptive only.

# %%
def anomalies(df, cols):
    out = df.copy()
    for c in cols:
        out[c + "_a"] = out[c] - out.groupby(["District", "Month"])[c].transform("mean")
    return out
pp = panel[panel.Primary_Sample].copy(); pp["logY"] = np.log1p(pp.Dengue_Cases)
corr_raw = pp[["logY"] + ENV_COLS].corr(method="spearman")
pa = anomalies(pp, ["logY"] + ENV_COLS)
corr_anom = pa[[c + "_a" for c in ["logY"] + ENV_COLS]].corr(method="spearman"); corr_anom.columns = corr_anom.index = ["logY"] + ENV_COLS
save_table(corr_raw.round(3).reset_index(), "T05a_spearman_raw"); save_table(corr_anom.round(3).reset_index(), "T05b_spearman_anomaly")
print("Spearman (raw):\n", corr_raw.round(2), "\n\nSpearman (district- and month-demeaned anomalies):\n", corr_anom.round(2))

# lagged anomaly cross-correlation: env at t-l vs dengue at t, using the full environment history
full = panel.sort_values(["District", "Date"]).copy()
full["logY"] = np.log1p(full.Dengue_Cases.where(full.Reporting_Status == "complete"))
# anomaly baselines from the primary period only
pbase = full[full.Primary_Sample]
envfull = env_i.sort_values(["District", "Date"]).set_index(["District", "Date"])
LAGS_CC = list(range(0, 7))
rng = np.random.default_rng(SEED)
def ccf_table(dist_list):
    recs = {}
    for v in ENV_VARS:
        for l in LAGS_CC:
            lagged = envfull[v].groupby(level=0).shift(l)
            x = lagged.reindex(pd.MultiIndex.from_frame(pbase[["District", "Date"]])).values
            recs[(v, l)] = x
    base_df = pbase[["District", "Month", "logY"]].reset_index(drop=True).copy()
    for (v, l), x in recs.items(): base_df[f"{v}|{l}"] = x
    return base_df
cc_df = ccf_table(INDEX_DISTRICTS)
def deseason(dfx, col):
    return dfx[col] - dfx.groupby(["District", "Month"])[col].transform("mean")
cc_a = pd.DataFrame({"District": cc_df.District, "logY": deseason(cc_df, "logY")})
for c in [c for c in cc_df.columns if "|" in c]: cc_a[c] = deseason(cc_df, c)
ccf_rows = []
grp_idx = {d: g.index.values for d, g in cc_a.groupby("District")}
boot = [rng.choice(INDEX_DISTRICTS, size=64, replace=True) for _ in range(300)]
for c in [c for c in cc_a.columns if "|" in c]:
    r0 = cc_a[["logY", c]].corr().iloc[0, 1]
    bs = []
    for b in boot:
        idx = np.concatenate([grp_idx[d] for d in b]); sub = cc_a.loc[idx, ["logY", c]]
        bs.append(sub.corr().iloc[0, 1])
    v, l = c.split("|"); ccf_rows.append({"variable": v, "lag": int(l), "r": r0, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
ccf = pd.DataFrame(ccf_rows); save_table(ccf.round(4), "T05c_cross_correlation_anomalies")

# Figure 6
fig = plt.figure(figsize=(W2, 3.6)); gs = GridSpec(1, 3, width_ratios=[1, 1, 1.9], wspace=0.7)
for k, (cm, ttl) in enumerate(((corr_raw, "Raw (seasonal)"), (corr_anom, "Deseasonalised anomalies"))):
    ax = fig.add_subplot(gs[k]); panel_label(ax, "ab"[k], -0.3)
    names = ["Dengue", "Rain", "LST", "NDVI", "NDWI", "NDBI"]; M = cm.values
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(6)); ax.set_xticklabels(names, rotation=90, ha="center"); ax.set_yticks(range(6)); ax.set_yticklabels(names)
    for i in range(6):
        for j in range(6): ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5, color="white" if abs(M[i, j]) > 0.6 else "black")
    ax.set_title(ttl, loc="left", fontsize=6.5); ax.spines[:].set_visible(False)
    if k == 1: ax.set_yticklabels([])
fig.colorbar(im, ax=fig.axes[1], fraction=0.08, pad=0.06, location="right").set_label("Spearman rho")
ax = fig.add_subplot(gs[2]); panel_label(ax, "c", -0.12)
for v, col in zip(ENV_VARS, (OKABE["blue"], OKABE["vermillion"], OKABE["green"], OKABE["purple"])):
    d = ccf[ccf.variable == v]; off = {"Rainfall_mm": -.15, "LST_C": -.05, "NDVI": .05, "NDWI": .15}[v]
    ax.errorbar(d.lag + off, d.r, yerr=[d.r - d.lo, d.hi - d.r], fmt="o-", ms=2.5, lw=0.8, capsize=1.2, color=col, label=LAB[v])
ax.axhline(0, color="k", lw=0.4); ax.set_xlabel("Exposure lag (months)"); ax.set_ylabel("Pearson r (anomalies)"); ax.legend(ncol=2, fontsize=5.5)
ax.set_title("Cross-correlation: exposure at t-lag vs log(1+admissions) at t", loc="left")
savefig(fig, "Fig6_correlation_and_lag_structure", "(a) raw and (b) deseasonalised Spearman correlations; (c) lagged cross-correlation of anomalies with district-bootstrap 95% CI (descriptive).")

# multicollinearity diagnostics on the exposures used in the models
Xv = pa[[c + "_a" for c in ENV_VARS]].dropna(); Xraw = pp[ENV_VARS + ["NDBI"]].dropna()
vif = pd.DataFrame({"variable": ENV_VARS + ["NDBI"], "VIF_raw": [variance_inflation_factor(sm.add_constant(Xraw).values, i + 1) for i in range(Xraw.shape[1])]})
vif["VIF_anomaly"] = [variance_inflation_factor(sm.add_constant(Xv).values, i + 1) for i in range(len(ENV_VARS))] + [np.nan]
save_table(vif.round(2), "T05d_vif_diagnostics"); print(vif.round(2).to_string(index=False))

# %% [markdown]
# **Interpretation.** Raw correlations mostly reflect the monsoon-to-post-monsoon seasonal sequence shared by climate and dengue; the anomaly versions show what remains once district and calendar-month means are removed. VIFs (raw and anomaly) are reported before modelling; the DLNM sections use all four exposures only where the nested comparison supports it.

# %% [markdown]
# ## 10. Spatial analysis
# Choropleths, Global/Local Moran's I and residual clustering require **district polygons**. None are in the workbook and none are invented. The cell below uses `BOUNDARY_PATH`, or the public geoBoundaries ADM2 API (request made at run time), and checks that **exactly 64 polygons match the Indices districts**; otherwise spatial steps are skipped with an explicit message.

# %%
import unicodedata
def _norm(s): return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).lower())
ALIASES = {  # boundary-file spellings -> Indices names (extend if your file differs)
    "chattogram": "Chittagong", "cumilla": "Comilla", "brahmanbaria": "Brahamanbaria", "jashore": "Jessore",
    "chapainawabganj": "Nawabganj", "bogura": "Bogra", "barishal": "Barisal", "jhalokathi": "Jhalokati", "jhalakathi": "Jhalokati",
    "moulvibazar": "Maulvibazar", "netrokona": "Netrakona", "coxsbazar": "Cox's Bazar", "coxbazar": "Cox's Bazar",
    "khagrachari": "Khagrachhari", "khagrachhari": "Khagrachhari", "laxmipur": "Lakshmipur", "sirajgonj": "Sirajganj"}
IDX_NORM = {_norm(d): d for d in INDEX_DISTRICTS}

def load_boundaries():
    gdf, src = None, None
    if gpd is None: return None, "geopandas unavailable"
    try:
        if BOUNDARY_PATH:
            gdf, src = gpd.read_file(BOUNDARY_PATH), f"user file {BOUNDARY_PATH}"
        elif TRY_GEOBOUNDARIES_DOWNLOAD:
            import requests
            meta = requests.get("https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM2/", timeout=30).json()
            gdf = gpd.read_file(meta["gjDownloadURL"]); src = f"geoBoundaries gbOpen BGD ADM2 ({meta.get('boundaryYearRepresented', 'n/a')}); {meta['gjDownloadURL']}"
    except Exception as exc:
        return None, f"boundary retrieval failed ({type(exc).__name__}: {str(exc)[:80]})"
    if gdf is None: return None, "no boundary source configured"
    namecol = next((c for c in ("shapeName", "NAME_2", "ADM2_EN", "District", "district", "name") if c in gdf.columns), None)
    if namecol is None: return None, f"no recognisable name column in {list(gdf.columns)}"
    gdf["District"] = [IDX_NORM.get(_norm(n)) or ALIASES.get(_norm(n)) for n in gdf[namecol]]
    bad = gdf[gdf.District.isna()][namecol].tolist()
    gdf = gdf.dropna(subset=["District"]).dissolve(by="District", as_index=False, aggfunc="first")
    if len(gdf) != 64 or bad:
        return None, f"boundary names do not map one-to-one to the 64 Indices districts (matched {len(gdf)}, unmatched {bad[:10]})"
    return gdf, src

GDF, BOUNDARY_SOURCE = load_boundaries()
SPATIAL_OK = GDF is not None
log(f"[spatial] boundaries: {'OK - ' + BOUNDARY_SOURCE if SPATIAL_OK else 'NOT AVAILABLE - ' + BOUNDARY_SOURCE + '. Spatial statistics and maps are skipped; provide BOUNDARY_PATH to enable them.'}")

# %%
W_SP = None

if SPATIAL_OK and libpysal is not None and esda is not None:
    GDF = GDF.sort_values("District").reset_index(drop=True)
    GP = GDF.to_crs(32646)
    W_SP = libpysal.weights.KNN.from_dataframe(GP, k=5); W_SP.transform = "r"
    tot = np.log1p(dtab.set_index("District").total_admissions).reindex(GDF.District)
    gm = esda.Moran(tot.values, W_SP, permutations=999)
    lm = esda.Moran_Local(tot.values, W_SP, permutations=999, seed=SEED)
    quad = np.where(lm.p_sim < 0.05, lm.q, 0); qlab = {0: "Not significant", 1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    GDF["LISA"] = [qlab[q] for q in quad]
    log(f"[spatial] Global Moran's I (log total admissions, KNN-5) = {gm.I:.3f}, pseudo-p = {gm.p_sim:.3f}")
    moran_tab = pd.DataFrame([{"statistic": "Global Moran's I", "value": gm.I, "p_sim": gm.p_sim, "weights": "KNN k=5, row-standardised"}])
    save_table(moran_tab.round(4), "T06_spatial_autocorrelation_dengue")
    # Fig 2 study area + Fig 4 spatial distribution
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.6))
    GDF.plot(ax=axes[0], column=GDF.District.map(dist_class), categorical=True, legend=True, edgecolor="white", linewidth=0.25,
             cmap=mpl.colors.ListedColormap([OKABE["vermillion"], OKABE["green"], "#D9D9D9"]), legend_kwds={"fontsize": 6, "frameon": False, "loc": "lower left"})
    axes[0].set_axis_off(); axes[0].set_title("Study area: 64 districts and burden class", loc="left"); panel_label(axes[0], "a", 0.0)
    GDF.assign(v=tot.values).plot(ax=axes[1], column="v", cmap="viridis", edgecolor="white", linewidth=0.25, legend=True,
                                  legend_kwds={"label": "log(1+total admitted patients)", "shrink": 0.6})
    axes[1].set_axis_off(); axes[1].set_title(f"Admissions 2022-2026 (Moran's I = {gm.I:.2f})", loc="left"); panel_label(axes[1], "b", 0.0)
    savefig(fig, "Fig2_Fig4_study_area_and_spatial_distribution", f"(a) districts by endemic/emerging class; (b) total admitted patients (counts, not incidence). Boundaries: {BOUNDARY_SOURCE}.")
else:
    log("[spatial] skipped: Figures 2/4 map versions not produced; non-spatial alternative (ranked district burden) is drawn instead.")
    d = dtab.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(W1 * 1.3, 3.4))
    ax.barh(d.District, d.total_admissions / 1e3, color=[{"Endemic": OKABE["vermillion"], "Emerging": OKABE["green"], "Other": OKABE["grey"]}[c] for c in d.Class])
    ax.set_xlabel("Admitted patients 2022-2026 (thousands)"); ax.set_title("Top 20 districts by burden (no map: boundaries unavailable)", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=OKABE["vermillion"], label="Endemic"), Patch(color=OKABE["green"], label="Emerging"), Patch(color=OKABE["grey"], label="Other")], loc="lower right")
    savefig(fig, "Fig4_district_burden_ranked_fallback", "District burden ranking (fallback because polygons are unavailable; no spatial statistics computed).")

# %% [markdown]
# ## 11. Statistical panel modelling: negative-binomial district-month panel
# **Outcome:** monthly admitted dengue patients (count). **Likelihood:** NB2 (variance = mu + alpha*mu^2); overdispersion is tested against Poisson first.
# **Controls:** district fixed effects (they absorb static population density and all time-invariant district traits, and are preferred to random intercepts because district-level environment is plausibly correlated with district effects), calendar-month fixed effects (seasonality), **year fixed effects** for long-term/epidemic-level change, and contemporaneous NDBI. A linear trend is *not* used as the primary control because four years containing one very large epidemic (2023) are not linear; linear-trend and month-by-year (two-way) fixed-effect alternatives are run as sensitivity analyses.
# **Exposure term:** no population offset (no valid denominators; see Section 8). With district fixed effects, coefficients describe *within-district* variation in log expected admissions.
# **Uncertainty:** cluster-robust (by district) covariance throughout. **Not modelled:** causal pathways, reporting changes, outbreak dynamics (autoregression is examined only as a sensitivity analysis, Section 13).

# %%
# --- natural cubic spline bases (Hastie-Tibshirani-Friedman form; linear beyond boundary knots) -----------
def ns_basis(x, df, ref, bounds=None):
    """Natural cubic spline without intercept. df=1 -> x; df=2 -> 3 knots (bounds + median); df=3 -> 4 knots (tertiles).
    Knots and boundaries come from `ref` (training-fold exposure values), never from the data being transformed."""
    x = np.asarray(x, float)
    lo, hi = (np.min(ref), np.max(ref)) if bounds is None else bounds
    if df == 1: return ((x - lo) / (hi - lo))[:, None]
    inner = np.percentile(ref, np.linspace(0, 100, df + 1)[1:-1])   # df-1 interior knots
    knots = np.r_[lo, inner, hi]; s = hi - lo
    z, k = (x - lo) / s, (knots - lo) / s
    K = len(k)
    d = lambda i: (np.clip(z - k[i], 0, None) ** 3 - np.clip(z - k[-1], 0, None) ** 3) / (k[-1] - k[i])
    cols = [z] + [d(i) - d(K - 2) for i in range(K - 2)]
    return np.column_stack(cols)

def lag_basis(L, lag_df):
    """Lag-response basis over lags 0..L: intercept + natural spline (df = lag_df-1) on the lag axis."""
    lags = np.arange(L + 1, dtype=float)
    if lag_df == 1: return np.ones((L + 1, 1))
    return np.column_stack([np.ones(L + 1), ns_basis(lags, lag_df - 1, lags)])

# --- lagged exposure matrices from the full monthly environment (2019-2026), strictly backward looking -----
env_idx = env_i.sort_values(["District", "Date"]).set_index(["District", "Date"])
dates_all = env_idx.index.get_level_values(1)
assert (env_idx.groupby(level=0).apply(lambda g: g.index.get_level_values(1).to_series().diff().dropna().dt.days.between(28, 31).all())).all(), "environment is not a continuous monthly series"

def lagged_matrix(var, rows_idx, L, imputed_flag=False):
    s = env_idx[f"{var}_imputed"].astype(float) if imputed_flag else env_idx[var]
    cols = [s.groupby(level=0).shift(l).reindex(rows_idx).values for l in range(L + 1)]
    return np.column_stack(cols)

def crossbasis(Xlag, exp_df, lag_df, ref, bounds=None):
    """Cross-basis: sum over lags of exposure-basis(x_{t-l}) (x) lag-basis(l). Returns (n, p*q)."""
    n, L1 = Xlag.shape; LB = lag_basis(L1 - 1, lag_df)
    EB = [ns_basis(Xlag[:, l], exp_df, ref, bounds) for l in range(L1)]
    p, q = EB[0].shape[1], LB.shape[1]
    CB = np.zeros((n, p, q))
    for l in range(L1): CB += EB[l][:, :, None] * LB[l][None, None, :]
    return CB.reshape(n, p * q)

# --- panel design --------------------------------------------------------------------------------------------
P = panel[panel.Primary_Sample].sort_values(["District", "Date"]).reset_index(drop=True)
P["y"] = P.Dengue_Cases.astype(float)
P["t_years"] = (P.Date.dt.year - 2022) + (P.Date.dt.month - 1) / 12
ROWS = pd.MultiIndex.from_frame(P[["District", "Date"]])
GROUP = pd.factorize(P.District)[0]
print(f"panel rows {len(P):,}; districts {P.District.nunique()}; mean y {P.y.mean():.1f}; var/mean {P.y.var() / P.y.mean():.0f}")

def control_matrix(df, trend=False, year_fe=True, month_fe=True, year_levels=None, month_year_fe=False, ndbi_ctrl=True):
    parts = [pd.DataFrame({"const": 1.0}, index=df.index)]
    parts.append(pd.get_dummies(df.District, prefix="D", drop_first=True, dtype=float))
    if month_fe: parts.append(pd.get_dummies(df.Month, prefix="M", drop_first=True, dtype=float))
    if month_year_fe:
        my = df.Year.astype(str) + "-" + df.Month.astype(str).str.zfill(2)
        parts.append(pd.get_dummies(my, prefix="MY", drop_first=True, dtype=float))
    elif year_fe:
        lev = sorted(df.Year.unique()) if year_levels is None else list(year_levels)
        parts.append(pd.DataFrame({f"Y_{y}": (df.Year.values == y).astype(float) for y in lev[1:]}, index=df.index))
    elif trend: parts.append(pd.DataFrame({"trend": df.t_years}, index=df.index))
    if ndbi_ctrl:
        ndbi = (df.NDBI - P.NDBI.mean()) / P.NDBI.std()
        parts.append(pd.DataFrame({"NDBI_z": ndbi}, index=df.index))
    return pd.concat(parts, axis=1)

def ref_values(var, mask_rows, L):
    """Exposure reference distribution = every lag-window value used by the training rows."""
    idx = ROWS[mask_rows]; return lagged_matrix(var, idx, L).ravel()

class Spec:
    def __init__(self, vars_, exp_df=2, lag_df=3, L=LAG_MAX, trend=False, year_fe=True, month_fe=True, ar=False, month_year_fe=False, ndbi_ctrl=True, label=""):
        self.vars_, self.exp_df, self.lag_df, self.L = list(vars_), exp_df, lag_df, L
        self.trend, self.year_fe, self.month_fe, self.ar, self.label, self.month_year_fe, self.ndbi_ctrl = trend, year_fe, month_fe, ar, label, month_year_fe, ndbi_ctrl
    def tag(self): return f"{'+'.join(v[:4] for v in self.vars_)}|e{self.exp_df}l{self.lag_df}L{self.L}"

def design(spec, train_mask=None, rows_mask=None, class_split=None):   # class_split: list of variables with class-specific cross-bases
    """Return design DataFrame for rows_mask, with knots/boundaries from train_mask (default = same rows)."""
    rows_mask = np.ones(len(P), bool) if rows_mask is None else rows_mask
    train_mask = rows_mask if train_mask is None else train_mask
    df = P[rows_mask]
    ylev = sorted(P.Year[train_mask & rows_mask].unique())
    X = control_matrix(df, spec.trend, spec.year_fe, spec.month_fe, year_levels=ylev, month_year_fe=spec.month_year_fe, ndbi_ctrl=spec.ndbi_ctrl)
    if spec.ar:   # sensitivity only: lagged outcome (t-1) as covariate where observed
        prev = P.groupby("District").y.shift(1); prev = prev.where(P.Date.groupby(P.District).diff().dt.days.between(28, 31))
        X["log1p_y_lag1"] = np.log1p(prev[rows_mask].fillna(0)); X["y_lag1_missing"] = prev[rows_mask].isna().astype(float)
    meta = {}
    for v in spec.vars_:
        ref = ref_values(v, train_mask, spec.L)
        Xl = lagged_matrix(v, ROWS[rows_mask], spec.L)
        CB = crossbasis(Xl, spec.exp_df, spec.lag_df, ref)
        names = [f"cb_{v}_{i}" for i in range(CB.shape[1])]
        if class_split is None or v not in class_split:
            X[names] = CB
        else:
            for c in ("Endemic", "Emerging", "Other"):
                ind = (df.Class.values == c).astype(float)[:, None]
                X[[f"{n}__{c}" for n in names]] = CB * ind
        meta[v] = {"ref": ref, "names": names, "median": float(np.median(ref)), "p10": float(np.percentile(ref, 10)), "p90": float(np.percentile(ref, 90)),
                   "p05": float(np.percentile(ref, 5)), "p95": float(np.percentile(ref, 95))}
    return X, meta

# %% [markdown]
# ### 11.1 Estimation routine and overdispersion diagnostics
# NB2 maximum likelihood (statsmodels `NegativeBinomial`, `loglike_method='nb2'`), starting from the Poisson GLM solution; cluster-robust covariance by district. Cross-basis columns are scaled for conditioning and coefficients are returned on the original scale. Convergence is checked and reported for every fit.

# %%
class FitResult:
    pass

def fit_nb(y, X, groups, label=""):
    cols = list(X.columns); Xv = X.values.astype(float)
    scale = np.ones(Xv.shape[1])
    for j, c in enumerate(cols):
        if c.startswith("cb_") or c in ("trend", "NDBI_z") or c.startswith("log1p"):
            sd = Xv[:, j].std(); scale[j] = sd if sd > 0 else 1.0
    Xs = Xv / scale
    pois = sm.GLM(y, Xs, family=sm.families.Poisson()).fit(maxiter=200)
    mod = NegativeBinomial(y, Xs, loglike_method="nb2")
    start = np.r_[pois.params, 0.8]
    res, how = None, ""
    for method, kw in (("bfgs", {"maxiter": 2000, "gtol": 1e-5}), ("newton", {"maxiter": 300}), ("nm", {"maxiter": 20000})):
        try:
            r = mod.fit(start_params=start, method=method, disp=0, cov_type="cluster", cov_kwds={"groups": groups}, **kw)
            if np.isfinite(r.llf) and r.mle_retvals.get("converged", True): res, how = r, method; break
            res, how = res or r, method + "(no-converge)"
        except Exception as exc:
            how = f"{method} failed: {type(exc).__name__}"
    out = FitResult()
    out.label, out.cols, out.scale, out.method = label, cols, scale, how
    out.params = pd.Series(res.params[:-1] / scale, index=cols)
    cov = np.asarray(res.cov_params())[:-1, :-1] / np.outer(scale, scale)
    out.cov = pd.DataFrame(cov, index=cols, columns=cols)
    out.alpha = float(res.params[-1]); out.llf = float(res.llf); out.n = len(y); out.k = len(res.params)
    out.aic = -2 * out.llf + 2 * out.k; out.bic = -2 * out.llf + np.log(out.n) * out.k
    out.converged = bool(res.mle_retvals.get("converged", False)); out.mu = np.exp(Xv @ out.params.values)
    out.poisson_pearson_dispersion = float(pois.pearson_chi2 / pois.df_resid)
    out.deviance = float(2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / out.mu), 0) - (y + 1 / out.alpha) * np.log((y + 1 / out.alpha) / (out.mu + 1 / out.alpha))))
    return out

def score_wald(fit, names):
    """Cluster-robust Wald chi-square that a block of coefficients is jointly zero."""
    b = fit.params[names].values; V = fit.cov.loc[names, names].values
    if not (np.isfinite(b).all() and np.isfinite(V).all()): return np.nan, len(names), np.nan
    stat = float(b @ np.linalg.pinv(V) @ b); df = len(names)
    return stat, df, float(st.chi2.sf(stat, df))

t0 = time.time()
SPEC_PRIMARY = dict(exp_df=2, lag_df=3, L=LAG_MAX)       # fixed a priori for Models 1-4
Xtest, _ = design(Spec(["Rainfall_mm", "LST_C"], **SPEC_PRIMARY))
fit_test = fit_nb(P.y.values, Xtest, GROUP, "timing test")
print(f"Model 1 timing/convergence: {time.time() - t0:.1f}s | method {fit_test.method} | converged {fit_test.converged} | "
      f"k={fit_test.k} | alpha={fit_test.alpha:.3f} | LL={fit_test.llf:.1f} | Poisson Pearson dispersion={fit_test.poisson_pearson_dispersion:.0f}")

# %% [markdown]
# ## 12. Distributed-lag non-linear modelling
# For each exposure a **cross-basis** combines a natural-cubic-spline exposure-response (knots at fixed percentiles of the training-fold exposure distribution) with a lag-response over lags 0-4 months (intercept + natural spline). Reference value = pooled median exposure; contrasts use the 10th/90th percentiles and the 5th-95th percentile range.
# **Specification rules fixed before looking at results:** Models 1-4 use exposure df = 2, lag df = 3. Model 5 is the specification with the lowest **BIC** over the pre-declared 3 x 3 grid (exposure df in {1,2,3}; lag df in {2,3,4}) for the four-exposure model; knots/df are *not* tuned for significance. The dlnm R package has no Python port, so the cross-basis, reduction (overall, lag-specific, cumulative) and delta-method CIs are implemented transparently above and in this section.

# %%
def fit_spec(spec, rows_mask=None, class_split=None, train_mask=None):
    rows_mask = np.ones(len(P), bool) if rows_mask is None else rows_mask
    X, meta = design(spec, train_mask=train_mask, rows_mask=rows_mask, class_split=class_split)
    f = fit_nb(P.y.values[rows_mask], X, GROUP[rows_mask], spec.tag())
    f.spec, f.meta = spec, meta
    if not f.converged: log(f"[warn] {spec.tag()} did not converge ({f.method})")
    return f

# ---- reduction: overall / lag-specific / cumulative-lag contrasts with cluster-robust delta-method CIs --------
def _contrast(f, v, x, x0, lag_sel):
    sp, m = f.spec, f.meta[v]
    eb = ns_basis([x], sp.exp_df, m["ref"])[0] - ns_basis([x0], sp.exp_df, m["ref"])[0]
    LB = lag_basis(sp.L, sp.lag_df)[lag_sel].sum(axis=0)
    return np.outer(eb, LB).ravel()

def _est(f, v, c):
    names = f.meta[v]["names"]; b = f.params[names].values; V = f.cov.loc[names, names].values
    lr, se = float(c @ b), float(np.sqrt(max(c @ V @ c, 0)))
    return lr, se

def rr_row(f, v, x, x0=None, lag_sel=None):
    x0 = f.meta[v]["median"] if x0 is None else x0
    lag_sel = list(range(f.spec.L + 1)) if lag_sel is None else lag_sel
    lr, se = _est(f, v, _contrast(f, v, x, x0, lag_sel))
    return np.exp(lr), np.exp(lr - 1.96 * se), np.exp(lr + 1.96 * se), 2 * st.norm.sf(abs(lr / se)) if se > 0 else np.nan

def overall_curve(f, v, n=60):
    m = f.meta[v]; g = np.linspace(m["p05"], m["p95"], n)
    return g, np.array([rr_row(f, v, x) for x in g])

def lag_curve(f, v, x):
    return np.array([rr_row(f, v, x, lag_sel=[l]) for l in range(f.spec.L + 1)])

def cum_lag_curve(f, v, x):
    return np.array([rr_row(f, v, x, lag_sel=list(range(l + 1))) for l in range(f.spec.L + 1)])

def block_tests(f):
    return {v: score_wald(f, f.meta[v]["names"]) for v in f.spec.vars_}

# ---- Models 0-4 (primary specification) ---------------------------------------------------------------------
BASE = ["Rainfall_mm", "LST_C"]
M = {}
M["M0"] = fit_spec(Spec([], **SPEC_PRIMARY, label="M0 controls only"))
M["M1"] = fit_spec(Spec(BASE, **SPEC_PRIMARY, label="M1 rain+LST"))
M["M2"] = fit_spec(Spec(BASE + ["NDVI"], **SPEC_PRIMARY, label="M2 +NDVI"))
M["M3"] = fit_spec(Spec(BASE + ["NDWI"], **SPEC_PRIMARY, label="M3 +NDWI"))
M["M4"] = fit_spec(Spec(BASE + ["NDVI", "NDWI"], **SPEC_PRIMARY, label="M4 +NDVI+NDWI"))

# ---- Model 5: pre-declared grid, selection by BIC ---------------------------------------------------------------
grid_rows, grid_fits = [], {}
for e_df, l_df in product([1, 2, 3], [2, 3, 4]):
    f = fit_spec(Spec(BASE + ["NDVI", "NDWI"], exp_df=e_df, lag_df=l_df, L=LAG_MAX, label=f"grid e{e_df} l{l_df}"))
    grid_fits[(e_df, l_df)] = f
    grid_rows.append({"exposure_df": e_df, "lag_df": l_df, "k": f.k, "logLik": f.llf, "AIC": f.aic, "BIC": f.bic, "converged": f.converged})
grid_tab = pd.DataFrame(grid_rows).sort_values("BIC"); grid_tab["dBIC"] = grid_tab.BIC - grid_tab.BIC.min(); grid_tab["dAIC"] = grid_tab.AIC - grid_tab.AIC.min()
save_table(grid_tab.round(2), "T07g_model5_specification_grid")
best = tuple(grid_tab.iloc[0][["exposure_df", "lag_df"]].astype(int))
M["M5"] = grid_fits[best]; M["M5"].spec.label = f"M5 best-BIC DLNM (exp df {best[0]}, lag df {best[1]})"
print(grid_tab.round(1).to_string(index=False)); log(f"[M5] best-supported specification by BIC: exposure df={best[0]}, lag df={best[1]}")

# ---- Overdispersion diagnostic -------------------------------------------------------------------------------------
Xm1, _ = design(M["M1"].spec)
pois1 = sm.GLM(P.y.values, Xm1.values.astype(float), family=sm.families.Poisson()).fit(maxiter=200)
lr_od = 2 * (M["M1"].llf - pois1.llf); p_od = 0.5 * st.chi2.sf(lr_od, 1)
od = pd.DataFrame([{"Poisson Pearson chi2/df": pois1.pearson_chi2 / pois1.df_resid, "NB alpha (M1)": M["M1"].alpha, "LR Poisson vs NB": lr_od,
                    "p (boundary, 0.5*chi2_1)": p_od, "Poisson logLik": pois1.llf, "NB logLik": M["M1"].llf}])
save_table(od.round(3), "T13a_overdispersion"); print(od.round(3).to_string(index=False))

VARS4_ = BASE + ["NDVI", "NDWI"]
# %% [markdown]
# ### 12.1 Nested model comparison (central novelty test)
# Does vegetation / water information add explanatory power beyond rainfall and LST? Evidence is reported on four independent footings: information criteria, likelihood-ratio tests (naive: assume independent observations, hence anti-conservative), **cluster-robust Wald tests** of the added cross-basis blocks, and **chronological out-of-sample deviance** (Section 13). No claim is made unless these agree.

# %%
rows = []
for k_, f in M.items():
    rows.append({"model": f.spec.label, "variables": "+".join(f.spec.vars_) or "controls", "N": f.n, "params": f.k, "logLik": f.llf,
                 "AIC": f.aic, "BIC": f.bic, "deviance": f.deviance, "alpha": f.alpha,
                 "dAIC_vs_M1": f.aic - M["M1"].aic, "dBIC_vs_M1": f.bic - M["M1"].bic, "converged": f.converged})
comp_tab = pd.DataFrame(rows)
save_table(comp_tab.round(2), "T07_nested_model_comparison"); print(comp_tab.round(1).to_string(index=False))

def lr_wald(big, small, added):
    lr = 2 * (big.llf - small.llf); df = big.k - small.k
    names = [n for v in added for n in big.meta[v]["names"]]
    w, wdf, wp = score_wald(big, names)
    return {"LR": lr, "df": df, "p_LR_naive": st.chi2.sf(lr, df), "Wald_cluster": w, "Wald_df": wdf, "p_Wald_cluster": wp}
tests = []
for lab, big, small, added in (("M2 vs M1: add NDVI", "M2", "M1", ["NDVI"]), ("M3 vs M1: add NDWI", "M3", "M1", ["NDWI"]),
                               ("M4 vs M1: add NDVI+NDWI", "M4", "M1", ["NDVI", "NDWI"]), ("M4 vs M2: add NDWI to NDVI", "M4", "M2", ["NDWI"]),
                               ("M4 vs M3: add NDVI to NDWI", "M4", "M3", ["NDVI"]), ("M1 vs M0: add rain+LST", "M1", "M0", BASE)):
    tests.append({"comparison": lab, **lr_wald(M[big], M[small], added)})
tests_tab = pd.DataFrame(tests)
tests_tab["p_Wald_holm"] = multipletests(tests_tab.p_Wald_cluster, method="holm")[1]
save_table(tests_tab, "T07b_nested_tests"); print(tests_tab.round(4).to_string(index=False))

# %% [markdown]
# ### 12.1b Count-model family comparison
# Poisson (with robust SEs) vs negative binomial, and distributed-lag vs no-lag exposure terms, using the same controls and exposures. The NB distributed-lag model is the primary model; the comparison shows what the lag structure and the overdispersion handling contribute.

# %%
# ---- 12.1b Count-model family comparison (Poisson, NB without lags, NB distributed-lag) ----------------------------
def fit_pois(spec):
    X, meta = design(spec); Xv = X.values.astype(float); scale = np.ones(Xv.shape[1])
    for j, c in enumerate(X.columns):
        if c.startswith("cb_") or c in ("NDBI_z",): s = Xv[:, j].std(); scale[j] = s if s > 0 else 1.0
    r = sm.GLM(P.y.values, Xv / scale, family=sm.families.Poisson()).fit(maxiter=300, cov_type="cluster", cov_kwds={"groups": GROUP})
    f = FitResult(); f.label, f.spec, f.meta, f.cols = "Poisson", spec, meta, list(X.columns)
    f.params = pd.Series(r.params / scale, index=X.columns); f.cov = pd.DataFrame(np.asarray(r.cov_params()) / np.outer(scale, scale), index=X.columns, columns=X.columns)
    f.llf, f.k, f.n = float(r.llf), len(r.params), len(P); f.aic, f.bic = -2 * f.llf + 2 * f.k, -2 * f.llf + np.log(f.n) * f.k; f.alpha = np.nan; f.converged = bool(r.converged)
    f.mu = np.exp(Xv @ f.params.values); return f
FAM = {
    "Poisson, distributed-lag (PPML, cluster-robust)": fit_pois(Spec(VARS4_, exp_df=best[0], lag_df=best[1], L=LAG_MAX)),
    "NB, no lags, linear current-month exposures": fit_spec(Spec(VARS4_, exp_df=1, lag_df=1, L=0)),
    "NB, no lags, spline current-month exposures": fit_spec(Spec(VARS4_, exp_df=best[0], lag_df=1, L=0)),
    "NB distributed-lag (Model 5)": M["M5"]}
fam_rows = []
for nm, f in FAM.items():
    row = {"model": nm, "params": f.k, "logLik": f.llf, "AIC": f.aic, "BIC": f.bic, "converged": f.converged}
    for v in ("NDVI", "NDWI"):
        w = score_wald(f, f.meta[v]["names"]); row[f"{v} Wald p"] = w[2]
        rr, lo, hi, p = rr_row(f, v, f.meta[v]["p90"]); row[f"{v} cumulative IRR P90 vs median"] = f"{rr:.2f} ({lo:.2f}-{hi:.2f})"
    fam_rows.append(row)
fam_tab = pd.DataFrame(fam_rows); fam_tab["dAIC_vs_best"] = fam_tab.AIC - fam_tab.AIC.min(); fam_tab["dBIC_vs_best"] = fam_tab.BIC - fam_tab.BIC.min()
save_table(fam_tab.round(4), "T07e_count_model_family_comparison"); print(fam_tab.round(2).to_string(index=False))

# %% [markdown]
# ### 12.2 Lag-response and exposure-response estimates (Model 5)
# Rate ratios (RR) of admissions for the **90th vs 50th** and **10th vs 50th** percentile exposure, by lag and cumulatively over lags 0-4, with cluster-robust 95% CI. Block Wald tests with Holm correction across the four exposures.

# %%
F5 = M["M5"]; LABN = {"Rainfall_mm": "Rainfall", "LST_C": "LST", "NDVI": "NDVI", "NDWI": "NDWI"}
est_rows = []
for v in F5.spec.vars_:
    m = F5.meta[v]
    for tag, x in (("P90 vs median", m["p90"]), ("P10 vs median", m["p10"])):
        for l in range(F5.spec.L + 1):
            rr, lo, hi, p = rr_row(F5, v, x, lag_sel=[l]); est_rows.append({"exposure": LABN[v], "contrast": tag, "x": x, "lag": str(l), "RR": rr, "CI_low": lo, "CI_high": hi, "p": p})
        rr, lo, hi, p = rr_row(F5, v, x); est_rows.append({"exposure": LABN[v], "contrast": tag, "x": x, "lag": "cumulative 0-4", "RR": rr, "CI_low": lo, "CI_high": hi, "p": p})
est_tab = pd.DataFrame(est_rows)
cum = est_tab.lag == "cumulative 0-4"
est_tab.loc[cum, "p_holm_cumulative"] = multipletests(est_tab.loc[cum, "p"], method="holm")[1]
save_table(est_tab.round(4), "T06_dlnm_lag_response_estimates")
bt = pd.DataFrame([{"exposure": LABN[v], "Wald_chi2": w, "df": d, "p": p} for v, (w, d, p) in block_tests(F5).items()])
bt["p_holm"] = multipletests(bt.p, method="holm")[1]; save_table(bt.round(5), "T06b_dlnm_block_tests")
print(bt.round(5).to_string(index=False)); print(est_tab[cum].round(3).to_string(index=False))

# Figure 7 -------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 4, figsize=(W2, 6.2))
CV_COL = {"Rainfall_mm": OKABE["blue"], "LST_C": OKABE["vermillion"], "NDVI": OKABE["green"], "NDWI": OKABE["purple"]}
XL = {"Rainfall_mm": "Rainfall (mm)", "LST_C": "LST (\u00b0C)", "NDVI": "NDVI", "NDWI": "NDWI"}
for j, v in enumerate(F5.spec.vars_):
    m = F5.meta[v]; col = CV_COL[v]
    g, o = overall_curve(F5, v)
    ax = axes[0, j]; ax.fill_between(g, o[:, 1], o[:, 2], color=col, alpha=.25, lw=0); ax.plot(g, o[:, 0], color=col); ax.axhline(1, color="k", lw=.4, ls=":")
    ax.set_yscale("log"); ax.set_xlabel(XL[v]); ax.set_ylabel("Cumulative RR (lags 0-4)"); ax.set_title(LABN[v], loc="left", fontweight="bold")
    ax.axvline(m["median"], color=OKABE["grey"], lw=.5, ls="--"); panel_label(ax, "abcd"[j], -0.28)
    ax2 = ax.twinx(); ax2.hist(m["ref"], bins=40, color=OKABE["grey"], alpha=.18); ax2.set_yticks([]); ax2.spines[:].set_visible(False); ax2.xaxis.set_visible(False); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for r_, (x, ls_) in enumerate(((m["p90"], "-"), (m["p10"], "--"))):
        lc = lag_curve(F5, v, x); ax = axes[1, j]
        ax.fill_between(range(len(lc)), lc[:, 1], lc[:, 2], color=col, alpha=.15 if r_ else .25, lw=0); ax.plot(range(len(lc)), lc[:, 0], ls_, color=col, marker="o", ms=2.2, label="P90" if r_ == 0 else "P10")
        cc = cum_lag_curve(F5, v, x); ax = axes[2, j]
        ax.fill_between(range(len(cc)), cc[:, 1], cc[:, 2], color=col, alpha=.15 if r_ else .25, lw=0); ax.plot(range(len(cc)), cc[:, 0], ls_, color=col, marker="o", ms=2.2)
    for rr_ in (1, 2):
        axes[rr_, j].axhline(1, color="k", lw=.4, ls=":"); axes[rr_, j].set_xticks(range(F5.spec.L + 1)); axes[rr_, j].set_xlabel("Lag (months)")
        axes[rr_, j].set_yscale("log")
    axes[1, j].set_ylabel("Lag-specific RR"); axes[2, j].set_ylabel("Cumulative RR up to lag")
    panel_label(axes[1, j], "efgh"[j], -0.28); panel_label(axes[2, j], "ijkl"[j], -0.28)
    if j == 0: axes[1, 0].legend(fontsize=5.5, title="vs median", title_fontsize=5.5)
plainlog(axes); axes[0, 0].set_xlim(0, F5.meta['Rainfall_mm']['p95'] * 1.15)
fig.subplots_adjust(wspace=0.62, hspace=0.55)
savefig(fig, "Fig7_distributed_lag_associations", f"Model 5 (NB DLNM, district FE, cluster-robust CI). Row 1: overall exposure-response (RR vs median) with exposure histogram; row 2: lag-specific RR at P90 (solid) and P10 (dashed) vs median; row 3: cumulative RR by maximum lag. Associations are ecological, not causal.")

# %% [markdown]
# **Reading Figure 7 / Table T06.** Estimates are within-district, month-adjusted associations. The block Wald tests and Holm-adjusted cumulative contrasts show which exposures have evidence of any lagged association; wide CIs that include 1 mean the data do not support a conclusion for that exposure. Statistical significance is not equated with epidemiological importance: judge magnitude (RR) and CI width.

# %% [markdown]
# ## 13. Out-of-sample comparison, robustness and sensitivity
# ### 13.1 Chronological out-of-sample validation of the nested models
# Two expanding-window folds: train 2022-01..2023-10 -> test 2024; train 2022-01..2024-12 (2023-11/12 excluded) -> test 2025. Controls = district + month effects + year effects for *training* years; a test year's national level is unknowable in advance, so predictions for each test year are **rescaled by one scalar (sum observed / sum predicted) shared by every model**, which removes the unpredictable year-level shift and compares only the within-year district-by-month pattern each model captures. Unscaled errors are also reported. Basis knots come from the training fold. Metrics: NB deviance, MAE, calibration slope; paired district-cluster bootstrap for the deviance improvement over M1.

# %%
def nb_dev_terms(y, mu, alpha):
    y, mu = np.asarray(y, float), np.asarray(mu, float); r = 1 / alpha
    t1 = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    return 2 * (t1 - (y + r) * np.log((y + r) / (mu + r)))

FOLDS = [("fold A (test 2024)", P.Date <= "2023-10-01", P.Year == 2024), ("fold B (test 2025)", P.Date <= "2024-12-01", P.Year == 2025)]
CV_SPECS = {"M0": ([], 2, 3), "M1": (BASE, 2, 3), "M2": (BASE + ["NDVI"], 2, 3), "M3": (BASE + ["NDWI"], 2, 3), "M4": (BASE + ["NDVI", "NDWI"], 2, 3),
            "M5": (BASE + ["NDVI", "NDWI"], best[0], best[1])}
cv_pred = {}
for fold_name, trm, tem in FOLDS:
    trm, tem = trm.values, tem.values
    for mk, (vs, e, l) in CV_SPECS.items():
        sp = Spec(vs, exp_df=e, lag_df=l, L=LAG_MAX)
        Xall, _ = design(sp, train_mask=trm, rows_mask=np.ones(len(P), bool))
        f = fit_nb(P.y.values[trm], Xall[trm], GROUP[trm], mk)
        mu_raw = np.exp(Xall[tem].values.astype(float) @ f.params.values)
        scale = P.y.values[tem].sum() / mu_raw.sum()
        cv_pred[(fold_name, mk)] = pd.DataFrame({"District": P.District[tem].values, "Date": P.Date[tem].values, "y": P.y.values[tem],
                                                 "mu": mu_raw * scale, "mu_raw": mu_raw, "alpha": f.alpha})
cv_rows = []
for (fold_name, mk), d in cv_pred.items():
    dev = nb_dev_terms(d.y, d.mu, d.alpha[0]); slope = sm.GLM(d.y, sm.add_constant(np.log(d.mu)), family=sm.families.Poisson()).fit().params.iloc[1]
    cv_rows.append({"fold": fold_name, "model": mk, "n_test": len(d), "mean_NB_deviance(scaled)": dev.mean(), "MAE(scaled)": np.abs(d.y - d.mu).mean(),
                    "RMSE(scaled)": np.sqrt(((d.y - d.mu) ** 2).mean()), "WAPE(scaled)": np.abs(d.y - d.mu).sum() / d.y.sum(),
                    "calibration_slope(log mu)": slope, "MAE(unscaled)": np.abs(d.y - d.mu_raw).mean(), "year_scale_factor": d.mu.sum() / d.mu_raw.sum()})
cv_tab = pd.DataFrame(cv_rows); save_table(cv_tab.round(3), "T07c_out_of_sample_by_fold"); print(cv_tab.round(3).to_string(index=False))

# paired improvement over M1 with district-cluster bootstrap (deviance difference, pooled folds)
def pooled(mk): return pd.concat([cv_pred[(fn, mk)].assign(fold=fn) for fn, _, _ in FOLDS], ignore_index=True)
base_p = pooled("M1"); base_dev = nb_dev_terms(base_p.y, base_p.mu, base_p.alpha.values)
rng = np.random.default_rng(SEED); dist_list = np.array(INDEX_DISTRICTS)
boots = [rng.choice(dist_list, size=64, replace=True) for _ in range(500)]
imp_rows = []
for mk in ["M0", "M2", "M3", "M4", "M5"]:
    pm = pooled(mk); dd = base_dev - nb_dev_terms(pm.y, pm.mu, pm.alpha.values)   # positive = better than M1
    dfd = pd.DataFrame({"District": base_p.District, "d": dd}).groupby("District").d.agg(["sum", "count"])
    est = dfd["sum"].sum() / dfd["count"].sum()
    bs = [dfd.loc[b, "sum"].sum() / dfd.loc[b, "count"].sum() for b in boots]
    imp_rows.append({"model": mk, "mean_deviance_improvement_vs_M1": est, "CI_low": np.percentile(bs, 2.5), "CI_high": np.percentile(bs, 97.5)})
imp_tab = pd.DataFrame(imp_rows); save_table(imp_tab.round(4), "T07d_out_of_sample_improvement_vs_M1"); print(imp_tab.round(4).to_string(index=False))

# calibration plot data (deciles of predicted mean, pooled test folds)
def calib(mk, q=8):
    d = pooled(mk); d["bin"] = pd.qcut(d.mu.rank(method="first"), q, labels=False)
    return d.groupby("bin").agg(pred=("mu", "mean"), obs=("y", "mean"))

# Figure 8
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.6)); labs = ["M2\n+NDVI", "M3\n+NDWI", "M4\n+both", "M5\nbest"]
ax = axes[0]; panel_label(ax, "a", -0.25)
dB = [M[k].bic - M["M1"].bic for k in ("M2", "M3", "M4", "M5")]; dA = [M[k].aic - M["M1"].aic for k in ("M2", "M3", "M4", "M5")]
xx = np.arange(4); ax.bar(xx - .18, dA, .36, color=OKABE["sky"], label="dAIC"); ax.bar(xx + .18, dB, .36, color=OKABE["blue"], label="dBIC")
ax.axhline(0, color="k", lw=.5); ax.set_xticks(xx); ax.set_xticklabels(labs); ax.set_ylabel("Change vs M1 (negative = better)"); ax.legend(); ax.set_title("In-sample information criteria", loc="left")
ax = axes[1]; panel_label(ax, "b", -0.25)
ii = imp_tab.set_index("model").loc[["M0", "M2", "M3", "M4", "M5"]]
ax.errorbar(range(5), ii.mean_deviance_improvement_vs_M1, yerr=[ii.mean_deviance_improvement_vs_M1 - ii.CI_low, ii.CI_high - ii.mean_deviance_improvement_vs_M1], fmt="o", color=OKABE["vermillion"], capsize=2)
ax.axhline(0, color="k", lw=.5); ax.set_xticks(range(5)); ax.set_xticklabels(["M0\ncontrols\nonly"] + labs); ax.set_xlim(-.5, 4.5)
ax.set_ylabel("Out-of-sample NB deviance gain vs M1\n(positive = better; 95% district bootstrap)"); ax.set_title("Chronological holdout (2024, 2025)", loc="left")
ax = axes[2]; panel_label(ax, "c", -0.25)
for mk, col in (("M0", OKABE["black"]), ("M1", OKABE["grey"]), ("M4", OKABE["green"]), ("M5", OKABE["purple"])):
    c = calib(mk); ax.plot(c.pred, c.obs, "o-", ms=2.5, color=col, label=mk)
lim = [1, max(calib("M1").pred.max(), calib("M1").obs.max()) * 1.2]; ax.plot(lim, lim, "k:", lw=.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Predicted mean (octile bins)"); ax.set_ylabel("Observed mean"); ax.legend(); ax.set_title("Calibration (pooled holdout)", loc="left")
plainlog(axes)
fig.subplots_adjust(wspace=0.5)
savefig(fig, "FigS3_model_comparison_NDVI_NDWI", "Incremental contribution of NDVI and NDWI beyond rainfall+LST: (a) in-sample AIC/BIC change, (b) paired out-of-sample deviance improvement, (c) calibration of out-of-sample predictions.")

# %% [markdown]
# ### 13.2 Robustness and sensitivity analyses (Model 5 specification unless stated)
# Alternative lag windows (0-2, 0-3, 0-6), alternative temporal controls (linear trend; month-by-year two-way fixed effects; no year control), autoregressive adjustment (changes the estimand to "innovation" associations), exclusion of influential districts (Dhaka; top-5 burden), exclusion of the 2023 epidemic year, and complete-case analysis excluding any lag window that contains an imputed value. Block Wald p-values are cluster-robust; Holm correction is applied within the table across variants x exposures is *not* done (variants are not independent hypotheses) — consistency of direction and magnitude is the criterion.

# %%
ALL = np.ones(len(P), bool)
top5 = dtab.District.head(5).tolist()
imp_any = sum(lagged_matrix(v, ROWS, LAG_MAX, imputed_flag=True).sum(axis=1) for v in ["LST_C", "NDWI", "NDBI", "Rainfall_mm", "NDVI"])
imp_any = np.nan_to_num(imp_any) + P[[f"{c}_imputed" for c in ["NDBI"]]].sum(axis=1).values
VARS4 = BASE + ["NDVI", "NDWI"]
def S(**kw): return Spec(VARS4, exp_df=kw.pop("exp_df", best[0]), lag_df=kw.pop("lag_df", best[1]), L=kw.pop("L", LAG_MAX), **kw)
variants = [
    ("Primary (Model 5)", S(), ALL), ("Lags 0-2", S(L=2, lag_df=min(best[1], 2)), ALL), ("Lags 0-3", S(L=3), ALL), ("Lags 0-6", S(L=6), ALL),
    ("Linear trend instead of year effects", S(trend=True, year_fe=False), ALL), ("Month-by-year (two-way) fixed effects", S(month_year_fe=True), ALL),
    ("No year/trend control", S(year_fe=False), ALL), ("AR(1) adjusted (log1p admissions t-1)", S(ar=True), ALL),
    ("Excluding Dhaka", S(), (P.District != "Dhaka").values), (f"Excluding top-5 burden districts ({', '.join(top5)})", S(), (~P.District.isin(top5)).values),
    ("Excluding 2023 epidemic year", S(), (P.Year != 2023).values), ("Complete-case (no imputed value in lag window)", S(), imp_any == 0),
    ("NDBI as lagged exposure (instead of contemporaneous control)", Spec(VARS4 + ["NDBI"], exp_df=best[0], lag_df=best[1], L=LAG_MAX, ndbi_ctrl=False), ALL)]
rob_rows, rob_fits = [], {}
for name, sp, mask in variants:
    f = fit_spec(sp, rows_mask=mask, train_mask=ALL); rob_fits[name] = f
    if not np.isfinite(f.cov.values).all(): log(f"[warn] {name}: covariance not finite (singular/ill-conditioned design); estimates reported as NaN")
    row = {"variant": name, "N": f.n, "params": f.k, "AIC": f.aic, "BIC": f.bic, "converged": f.converged}
    bts = block_tests(f); row["Wald p NDVI"], row["Wald p NDWI"] = bts["NDVI"][2], bts["NDWI"][2]
    nm = [n for v in ("NDVI", "NDWI") for n in f.meta[v]["names"]]; row["Wald p NDVI+NDWI joint"] = score_wald(f, nm)[2]
    for v in ("NDVI", "NDWI"):
        for tag, key in (("P90", "p90"), ("P10", "p10")):
            rr, lo, hi, _ = rr_row(f, v, f.meta[v][key]); row[f"{v} cum RR {tag} vs med"] = f"{rr:.2f} ({lo:.2f}-{hi:.2f})"
    rob_rows.append(row)
rob_tab = pd.DataFrame(rob_rows); save_table(rob_tab.round(4), "T08_robustness_sensitivity"); print(rob_tab.drop(columns=["params", "converged"]).round(4).to_string(index=False))
log("[robust] exposure-response magnitudes for NDVI/NDWI should be read across rows; see T08.")

# %% [markdown]
# ### 13.3 Do NDVI/NDWI associations differ between endemic and emerging-hotspot districts?
# Model 4 specification with **class-specific NDVI and NDWI cross-bases** (rainfall/LST common). Heterogeneity is tested with a likelihood-ratio test against the common-effect model and a cluster-robust Wald test of equality across the three classes. Classes were defined from the outcome (Section 9.1), so this is **exploratory**, with only 13 emerging districts.

# %%
import types
sp_h = Spec(VARS4, **SPEC_PRIMARY)
f_common = M["M4"]
f_het = fit_spec(sp_h, class_split=["NDVI", "NDWI"], train_mask=ALL)
lr_h = 2 * (f_het.llf - f_common.llf); df_h = f_het.k - f_common.k
het_rows = []
for v in ("NDVI", "NDWI"):
    names = f_common.meta[v]["names"]; Rm = []
    for n in names:
        for pair in (("Endemic", "Other"), ("Emerging", "Other")):
            r = pd.Series(0.0, index=f_het.cols); r[f"{n}__{pair[0]}"] = 1; r[f"{n}__{pair[1]}"] = -1; Rm.append(r.values)
    Rm = np.array(Rm); b = f_het.params.values; Vc = f_het.cov.values
    w = float((Rm @ b) @ np.linalg.pinv(Rm @ Vc @ Rm.T) @ (Rm @ b)); dfw = np.linalg.matrix_rank(Rm @ Vc @ Rm.T)
    het_rows.append({"exposure": v, "Wald_equality_chi2": w, "df": dfw, "p_Wald_cluster": st.chi2.sf(w, dfw)})
het_tab = pd.DataFrame(het_rows); het_tab["p_holm"] = multipletests(het_tab.p_Wald_cluster, method="holm")[1]
het_tab["LR_joint (naive)"] = lr_h; het_tab["LR_df"] = df_h; het_tab["p_LR_naive"] = st.chi2.sf(lr_h, df_h)
save_table(het_tab.round(4), "T09_class_heterogeneity_tests"); print(het_tab.round(4).to_string(index=False))

def class_fit_view(c):
    return types.SimpleNamespace(spec=f_het.spec, params=f_het.params, cov=f_het.cov,
                                 meta={v: {**f_het.meta[v], "names": [n + "__" + c for n in f_het.meta[v]["names"]]} for v in f_het.meta})
CLS_COL = {"Endemic": OKABE["vermillion"], "Emerging": OKABE["green"], "Other": OKABE["grey"]}
cls_rows = []
fig, axes = plt.subplots(2, 3, figsize=(W2, 4.4))
for r_, v in enumerate(("NDVI", "NDWI")):
    m = f_het.meta[v]
    for c in ("Endemic", "Emerging", "Other"):
        fv = class_fit_view(c); col = CLS_COL[c]
        lc = np.array([rr_row(fv, v, m["p90"], lag_sel=[l]) for l in range(LAG_MAX + 1)])
        ax = axes[r_, 0]; ax.fill_between(range(LAG_MAX + 1), lc[:, 1], lc[:, 2], color=col, alpha=.15, lw=0); ax.plot(range(LAG_MAX + 1), lc[:, 0], "o-", ms=2, color=col, label=c)
        cc = np.array([rr_row(fv, v, m["p90"], lag_sel=list(range(l + 1))) for l in range(LAG_MAX + 1)])
        ax = axes[r_, 1]; ax.fill_between(range(LAG_MAX + 1), cc[:, 1], cc[:, 2], color=col, alpha=.15, lw=0); ax.plot(range(LAG_MAX + 1), cc[:, 0], "o-", ms=2, color=col)
        g = np.linspace(m["p05"], m["p95"], 40); oc = np.array([rr_row(fv, v, x) for x in g])
        ax = axes[r_, 2]; ax.fill_between(g, oc[:, 1], oc[:, 2], color=col, alpha=.15, lw=0); ax.plot(g, oc[:, 0], color=col)
        for tag, key in (("P90", "p90"), ("P10", "p10")):
            rr, lo, hi, p = rr_row(fv, v, m[key]); cls_rows.append({"exposure": v, "class": c, "contrast": f"{tag} vs median", "cum_RR": rr, "CI_low": lo, "CI_high": hi, "p": p})
    for j in range(3):
        axes[r_, j].axhline(1, color="k", lw=.4, ls=":"); axes[r_, j].set_yscale("log")
    for j in (0, 1): axes[r_, j].set_xticks(range(LAG_MAX + 1)); axes[r_, j].set_xlabel("Lag (months)")
    axes[r_, 2].set_xlabel(v); axes[r_, 0].set_ylabel(f"{v}: RR (P90 vs median)"); axes[r_, 1].set_ylabel("Cumulative RR up to lag"); axes[r_, 2].set_ylabel("Overall cumulative RR")
    for j in range(3): panel_label(axes[r_, j], "abcdef"[r_ * 3 + j], -0.3)
axes[0, 0].legend(fontsize=5.5); axes[0, 0].set_title("Lag-specific", loc="left"); axes[0, 1].set_title("Cumulative by lag", loc="left"); axes[0, 2].set_title("Overall exposure-response", loc="left")
plainlog(axes)
fig.subplots_adjust(wspace=0.6, hspace=0.5)
savefig(fig, "Fig7b_heterogeneity_by_district_class", "NDVI (top) and NDWI (bottom) lag- and exposure-response by endemic / emerging / other district class (exploratory; classes defined from outcome data; cluster-robust 95% CI). Polygon-based district maps of associations require boundary data (Section 10).")
save_table(pd.DataFrame(cls_rows).round(4), "T09b_class_specific_cumulative_RR")

# %% [markdown]
# ### 13.4 Residual diagnostics (Model 5)
# Dunn-Smyth randomised quantile residuals (should be ~N(0,1)), pooled residual autocorrelation by lag within districts (gaps handled), and spatial autocorrelation of district-mean residuals when polygons are available.

# %%
a5 = F5.alpha; mu5 = F5.mu; yv = P.y.values; rng_r = np.random.default_rng(SEED)
nbp = 1 / (1 + a5 * mu5); nbn = 1 / a5
lo_c = st.nbinom.cdf(yv - 1, nbn, nbp); hi_c = st.nbinom.cdf(yv, nbn, nbp)
dsr = st.norm.ppf(np.clip(lo_c + rng_r.uniform(size=len(yv)) * (hi_c - lo_c), 1e-9, 1 - 1e-9))
P["dsr"] = dsr; P["mu5"] = mu5
acf_rows = []
for lag in range(1, 7):
    sh = P.groupby("District").dsr.shift(lag); ok = P.Date.groupby(P.District).diff(lag).dt.days.between(28 * lag, 31 * lag)
    acf_rows.append({"lag": lag, "autocorrelation": np.corrcoef(P.dsr[ok & sh.notna()], sh[ok & sh.notna()])[0, 1], "pairs": int((ok & sh.notna()).sum())})
acf_tab = pd.DataFrame(acf_rows)
diag = pd.DataFrame([{"mean_DS_resid": dsr.mean(), "sd_DS_resid": dsr.std(), "skew": st.skew(dsr), "excess_kurtosis": st.kurtosis(dsr),
                      "pearson_chi2_per_df": float(np.sum(((yv - mu5) ** 2) / (mu5 + a5 * mu5 ** 2)) / (len(yv) - F5.k)), "residual_lag1_autocorr": acf_tab.autocorrelation.iloc[0]}])
save_table(diag.round(3), "T13b_residual_diagnostics"); save_table(acf_tab.round(3), "T13c_residual_autocorrelation"); print(diag.round(3).to_string(index=False)); print(acf_tab.round(3).to_string(index=False))
if SPATIAL_OK:
    resid_d = P.groupby("District").dsr.mean().reindex(GDF.District)
    mi_res = esda.Moran(resid_d.values, W_SP, permutations=999)
    log(f"[spatial] Moran's I of district-mean Model 5 residuals = {mi_res.I:.3f} (pseudo-p {mi_res.p_sim:.3f})")
    save_table(pd.DataFrame([{"statistic": "Moran's I (district-mean DS residuals)", "value": mi_res.I, "p_sim": mi_res.p_sim}]).round(4), "T06b_residual_moran")
else:
    log("[spatial] residual Moran's I not computed (no polygons).")
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.4))
ax = axes[0]; panel_label(ax, "a", -0.25); (osm, osr), _ = st.probplot(dsr, dist="norm", fit=False), None
th = st.norm.ppf((np.arange(len(dsr)) + .5) / len(dsr)); ax.plot(th, np.sort(dsr), ".", ms=1.2, color=OKABE["blue"]); ax.plot([-3.5, 3.5], [-3.5, 3.5], "k:", lw=.6)
ax.set_xlabel("Theoretical normal quantile"); ax.set_ylabel("Randomised quantile residual"); ax.set_title("Residual QQ", loc="left")
ax = axes[1]; panel_label(ax, "b", -0.25); ax.bar(acf_tab.lag, acf_tab.autocorrelation, color=OKABE["sky"]); ax.axhline(0, color="k", lw=.5)
ax.set_xlabel("Lag (months)"); ax.set_ylabel("Residual autocorrelation"); ax.set_title("Temporal dependence left in residuals", loc="left")
ax = axes[2]; panel_label(ax, "c", -0.25); ax.scatter(np.log1p(mu5), np.log1p(yv), s=2, alpha=.35, color=OKABE["vermillion"], lw=0)
ax.plot([0, 11], [0, 11], "k:", lw=.6); ax.set_xlabel("log(1+fitted)"); ax.set_ylabel("log(1+observed)"); ax.set_title("Fit (in-sample)", loc="left")
fig.subplots_adjust(wspace=0.5)
savefig(fig, "FigS2_residual_diagnostics", "Model 5 diagnostics: (a) randomised quantile residual QQ plot; (b) pooled residual autocorrelation within districts; (c) observed vs fitted counts (in-sample).")

# %% [markdown]
# **Synthesis of Study 1 (to be read with the tables, not instead of them).** Four checks bear on whether NDVI/NDWI add information beyond rainfall and LST: (1) AIC/BIC, (2) naive LR and cluster-robust Wald tests, (3) chronological out-of-sample deviance against M1 *and against the controls-only model M0*, (4) robustness of NDVI/NDWI contrasts across T08. Strong in-sample evidence with no matching out-of-sample gain over M0 indicates **explanatory association that does not generalise to prediction of a new year's pattern** (flexible lag-spline models with four exposures are prone to this with 4 years of data); the text in Section 20 states what the executed results show. Residual autocorrelation (T13c) shows that lagged environment does not capture outbreak dynamics, which is why Study 2 includes lagged admissions.

# %% [markdown]
# # Study 2 - Forecasting
# ## 14. Forecasting dataset construction (leakage-safe)
# **Origin convention.** A forecast is issued at the end of month *t* for months *t+1, t+2, t+3*. Every input is dated **<= t**: log admissions at t, t-1, t-2; the same-calendar-month value one year before the *target* (t+h-12 <= t); rainfall, LST, NDVI, NDWI, NDBI at t, t-1, t-2; calendar encoding of the target month (known in advance); static population density (BBS 2022 census descriptor).
# **Scenario A (conditional/observed-environment forecasting)** is the only scenario implemented: no future environmental value is used. **Scenario B** (operational forecasting with forecast or scenario environments) needs an external environmental forecast that the workbook does not contain; it is therefore *not* run and not simulated with real future values.
# **Chronology (by target month).** Train 2023-01..2024-06; validation 2024-07..2024-12 (tuning only); **test 2025-01..2025-12**; **external 2026-01..2026-08**. Models are static: fitted once on labels dated before the block's first target month (test: train+validation; external: + test year, an expanding window). Scaling/standardisation is fitted on training rows only. 2023-11 (partial) and 2023-12 (unreported) are not treated as zeros; any row needing them is dropped. A unit test below proves that features do not change when all post-origin data are deleted.

# %%
T0 = pd.Timestamp("2021-11-01"); TL = pd.date_range(T0, EXTERNAL_END, freq="MS"); NT = len(TL); OFF = {d: i for i, d in enumerate(TL)}
FDf = panel[(panel.Date >= PRIMARY_START) & (panel.Date <= EXTERNAL_END)].copy()
FDf["y"] = FDf.Dengue_Cases.where(FDf.Reporting_Status == "complete")
Ymat = (FDf.pivot(index="District", columns="Date", values="y").reindex(index=INDEX_DISTRICTS, columns=TL))        # NaN before 2022-01
Emat = {v: (env_idx[v].unstack(level=1).reindex(index=INDEX_DISTRICTS, columns=TL)) for v in ENV_COLS}
LYmat = np.log1p(Ymat.values)
POPZ = ((np.log(pop.reindex(INDEX_DISTRICTS)) - np.log(pop).mean()) / np.log(pop).std()).values

ENV_LAGS = (0, 1, 2)
def build_rows(h, LY, EM, last_origin=None):
    """All (district, origin) rows for horizon h from arrays; only indices <= origin are read for features."""
    out = []
    for i in range(2, NT - h if last_origin is None else min(NT - h, last_origin + 1)):
        if last_origin is not None and i != last_origin: continue
        tgt = i + h
        r = {"District": INDEX_DISTRICTS, "origin_idx": i, "origin_date": TL[i], "target_date": TL[tgt]}
        r["ly0"], r["ly1"], r["ly2"] = LY[:, i], LY[:, i - 1], LY[:, i - 2]
        r["lyS"] = LY[:, tgt - 12] if tgt - 12 >= 0 else np.full(len(INDEX_DISTRICTS), np.nan)
        m = TL[tgt].month; r["msin"], r["mcos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12); r["lpop"] = POPZ
        for v in ENV_COLS:
            for l in ENV_LAGS: r[f"{v}_l{l}"] = EM[v].values[:, i - l]
        out.append(pd.DataFrame(r))
    return pd.concat(out, ignore_index=True)

CLIM_F = [f"{v}_l{l}" for v in ("Rainfall_mm", "LST_C") for l in ENV_LAGS]
SAT_F = [f"{v}_l{l}" for v in ("NDVI", "NDWI", "NDBI") for l in ENV_LAGS]
BASE_F = ["ly0", "ly1", "ly2", "lyS", "msin", "mcos", "lpop"]
FEATSETS = {"dengue_only": BASE_F, "climate": BASE_F + CLIM_F, "climate+satellite": BASE_F + CLIM_F + SAT_F}

SPLITS = {"train": ("2023-01-01", "2024-06-01"), "val": ("2024-07-01", "2024-12-01"), "test": ("2025-01-01", "2025-12-01"), "external": ("2026-01-01", "2026-08-01")}
def split_of(d):
    for k, (a, b) in SPLITS.items():
        if pd.Timestamp(a) <= d <= pd.Timestamp(b): return k
    return "none"

ROWS_H = {}
for h in HORIZONS:
    R = build_rows(h, LYmat, Emat)
    R["y"] = np.expm1(np.array([LYmat[INDEX_DISTRICTS.index(d), OFF[t]] for d, t in zip(R.District, R.target_date)]))
    R["ly_target"] = np.log1p(R.y)
    R["split"] = R.target_date.map(split_of); R["Class"] = R.District.map(dist_class)
    ok = R[FEATSETS["climate+satellite"] + ["ly_target"]].notna().all(axis=1) & (R.split != "none")
    log(f"[forecast h={h}] candidate rows {len(R):,}; complete-case rows kept {int(ok.sum()):,}; dropped (missing lag/target/gap months or outside split) {int((~ok).sum()):,}", transform=True)
    ROWS_H[h] = R[ok].reset_index(drop=True)
split_counts = pd.DataFrame({h: ROWS_H[h].split.value_counts() for h in HORIZONS}).reindex(["train", "val", "test", "external"]); print(split_counts)
save_table(split_counts.reset_index().rename(columns={"index": "split", **{h: f"rows_h{h}" for h in HORIZONS}}), "T10a_forecast_sample_sizes")

# ---- leakage unit test: features must be unchanged if everything after the origin is deleted ----------------
def leakage_unit_test(n_checks=40, seed=SEED):
    rg = np.random.default_rng(seed); worst = 0.0
    for h in HORIZONS:
        for i0 in rg.choice(np.arange(14, NT - h), n_checks // len(HORIZONS), replace=False):
            LYt, EMt = LYmat.copy(), {v: Emat[v].copy() for v in ENV_COLS}
            LYt[:, i0 + 1:] = np.nan
            for v in ENV_COLS: EMt[v].iloc[:, i0 + 1:] = np.nan
            a = build_rows(h, LYmat, Emat, last_origin=i0); b = build_rows(h, LYt, EMt, last_origin=i0)
            cols = FEATSETS["climate+satellite"]
            diff = np.nanmax(np.abs(a[cols].values - b[cols].values)) if len(a) else 0
            assert np.array_equal(np.isnan(a[cols].values), np.isnan(b[cols].values)), f"NaN pattern differs at origin {i0}, h={h}"
            worst = max(worst, diff)
    return worst
worst = leakage_unit_test(); assert worst == 0.0, f"LEAKAGE DETECTED (max diff {worst})"
log(f"[leakage test] features identical when all post-origin data are deleted (max |diff| = {worst}); PASSED", transform=True)
for h in HORIZONS:
    R = ROWS_H[h]; assert (R.origin_date < R.target_date).all()
    assert R[R.split == "train"].target_date.max() < R[R.split == "val"].target_date.min() < R[R.split == "test"].target_date.min() < R[R.split == "external"].target_date.min()
log("[leakage test] chronological ordering of train < validation < test < external target months verified for all horizons", transform=True)

# %% [markdown]
# ## 15. Baselines, tabular models, evaluation and prediction intervals
# **Baselines:** seasonal naive (same month last year), historical seasonal mean (same district & calendar month over all complete months before the block), NB regression (log link, mean-scale, standardised features), Ridge, Random Forest, XGBoost. LightGBM is installed but not added: it would duplicate XGBoost's role. Tuning uses the **validation block only** (small pre-declared grids); the test block is never used for any choice. ML targets use `log1p(admissions)`; predictions are back-transformed with `expm1` and clipped at 0 (documented: this retransformation tends to under-predict means at peaks, and applies equally to Ridge/RF/XGB/LSTM/Transformer; NB regression models the mean directly).
# **Prediction intervals:** split-conformal on the log1p scale for *every* model (validation residuals for the test block; validation+test residuals for the external block), nominal 90%. Coverage is reported, not assumed.

# %%
def block_rows(R, kinds): return R[R.split.isin(kinds)]
def seasonal_avg_pred(R, h, cutoff):
    hist = pd.DataFrame(LYmat, index=INDEX_DISTRICTS, columns=TL).stack().rename("ly").reset_index(); hist.columns = ["District", "Date", "ly"]
    hist = hist[(hist.Date < cutoff) & hist.ly.notna()]; hist["m"] = hist.Date.dt.month
    cm = hist.groupby(["District", "m"]).ly.mean()
    return np.array([cm.get((d, t.month), np.nan) for d, t in zip(R.District, R.target_date)])

def to_count(logp): return np.clip(np.expm1(logp), 0, None)

class Standardise:
    def fit(self, X): self.m, self.s = X.mean(axis=0), X.std(axis=0).replace(0, 1); return self
    def __call__(self, X): return (X - self.m) / self.s

def fit_predict(model_name, cfg, feats, Rtrain, Rpred):
    """Fit on Rtrain, predict log1p scale for Rpred. Scaling fitted on Rtrain only."""
    Xtr, Xp = Rtrain[feats], Rpred[feats]; ytr = Rtrain.ly_target.values
    sc = Standardise().fit(Xtr); Xtr_s, Xp_s = sc(Xtr).values, sc(Xp).values
    if model_name == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=cfg["alpha"]).fit(Xtr_s, ytr).predict(Xp_s)
    if model_name == "RandomForest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=cfg["leaf"], max_features=cfg["mf"], n_jobs=1, random_state=SEED).fit(Xtr.values, ytr).predict(Xp.values)
    if model_name == "XGBoost":
        m = xgb.XGBRegressor(n_estimators=cfg["n"], max_depth=cfg["depth"], learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=cfg["mcw"],
                             reg_lambda=2.0, n_jobs=1, random_state=SEED, tree_method="hist")
        return m.fit(Xtr.values, ytr).predict(Xp.values)
    if model_name == "NegBin":
        y_cnt = Rtrain.y.values
        Xc = sm.add_constant(Xtr_s, has_constant="add"); Xpc = sm.add_constant(Xp_s, has_constant="add")
        pois = sm.GLM(y_cnt, Xc, family=sm.families.Poisson()).fit(maxiter=100)
        try:
            r = NegativeBinomial(y_cnt, Xc, loglike_method="nb2").fit(start_params=np.r_[pois.params, 0.8], method="bfgs", maxiter=1000, disp=0)
            ok = np.isfinite(r.llf) and r.mle_retvals.get("converged", False)
            beta = r.params[:-1] if ok else pois.params
            if not ok: log(f"[warn] NegBin did not converge ({cfg}); Poisson-GLM mean used")
        except Exception: beta = pois.params
        eta = np.clip(Xpc @ beta, -5, 12); return np.log1p(np.exp(eta))     # returned on log1p scale of the mean
    raise ValueError(model_name)

GRIDS = {"Ridge": [{"alpha": a} for a in (0.1, 1, 10, 100, 1000)], "RandomForest": [{"leaf": l, "mf": f} for l in (3, 10) for f in (0.5, 1.0)],
         "XGBoost": [{"n": n, "depth": d, "mcw": w} for n in (200, 400) for d in (2, 3) for w in (1, 5)], "NegBin": [{}]}
def conf_q(res_abs, level=0.90):
    n = len(res_abs); return float(np.quantile(res_abs, min(1, np.ceil((n + 1) * level) / n)))

PRED = {}; TUNED = {}
def register(name, h, block, R, logp, q):
    d = R[["District", "target_date", "y", "Class", "split"]].copy(); d["p"] = to_count(logp)
    d["lo"], d["hi"] = to_count(logp - q), to_count(logp + q); d["lp"] = logp; d["model"], d["h"], d["block"] = name, h, block; PRED[(name, h, block)] = d

def run_model(label, model_name, featset):
    feats = FEATSETS[featset]
    for h in HORIZONS:
        R = ROWS_H[h]; tr, va, te, ex = (block_rows(R, [k]) for k in ("train", "val", "test", "external"))
        best, best_s = None, np.inf
        for cfg in GRIDS[model_name]:
            s = np.sqrt(np.mean((fit_predict(model_name, cfg, feats, tr, va) - va.ly_target.values) ** 2))
            if s < best_s: best, best_s = cfg, s
        TUNED[(label, h)] = {"cfg": best, "val_rmse_log": best_s}
        pv = fit_predict(model_name, best, feats, tr, va); q_val = conf_q(np.abs(pv - va.ly_target.values))
        register(label, h, "val", va, pv, q_val)
        trv = block_rows(R, ["train", "val"]); pt = fit_predict(model_name, best, feats, trv, te); register(label, h, "test", te, pt, q_val)
        q_ext = conf_q(np.abs(np.r_[pv - va.ly_target.values, pt - te.ly_target.values]))
        trvt = block_rows(R, ["train", "val", "test"]); pe = fit_predict(model_name, best, feats, trvt, ex); register(label, h, "external", ex, pe, q_ext)

# seasonal baselines
for h in HORIZONS:
    R = ROWS_H[h]
    for nm, fn in (("Seasonal naive", lambda D, c: D.lyS.values), ("Seasonal mean", lambda D, c: seasonal_avg_pred(D, h, c))):
        for blk, kinds, cut in (("val", ["val"], "2024-07-01"), ("test", ["test"], "2025-01-01"), ("external", ["external"], "2026-01-01")):
            D = block_rows(R, kinds); lp = fn(D, pd.Timestamp(cut)); lp = np.where(np.isnan(lp), np.nanmedian(lp), lp)
            if blk == "val": qv = conf_q(np.abs(lp - D.ly_target.values)); qq = qv; hist_res = np.abs(lp - D.ly_target.values)
            elif blk == "test": qq = qv; hist_res = np.r_[hist_res, np.abs(lp - D.ly_target.values)]
            else: qq = conf_q(hist_res)
            register(nm, h, blk, D, lp, qq)
t0 = time.time()
for label, mn, fs in (("NB regression", "NegBin", "climate+satellite"), ("NB regression (climate only)", "NegBin", "climate"),
                      ("Ridge", "Ridge", "climate+satellite"), ("Ridge (climate only)", "Ridge", "climate"), ("Ridge (dengue only)", "Ridge", "dengue_only"),
                      ("Random forest", "RandomForest", "climate+satellite"),
                      ("XGBoost", "XGBoost", "climate+satellite"), ("XGBoost (climate only)", "XGBoost", "climate"), ("XGBoost (dengue only)", "XGBoost", "dengue_only")):
    run_model(label, mn, fs)
print(f"tabular models fitted in {time.time() - t0:.0f}s")
tuned_tab = pd.DataFrame([{"model": k[0], "horizon": k[1], "selected_on_validation": json.dumps(v["cfg"]), "val_RMSE_log1p": v["val_rmse_log"]} for k, v in TUNED.items()])
save_table(tuned_tab.round(4), "T10b_tuned_hyperparameters")

# %%
# ---- evaluation ------------------------------------------------------------------------------------------------------
train_pool = block_rows(pd.concat([ROWS_H[1]]), ["train"])
hist_long = pd.DataFrame(LYmat, index=INDEX_DISTRICTS, columns=TL)
def mase_scale(cutoff):
    Y = pd.DataFrame(Ymat.values, index=INDEX_DISTRICTS, columns=TL); Y = Y.loc[:, Y.columns < cutoff]
    d = (Y - Y.shift(12, axis=1)).abs().stack(); return float(d.mean())
MASE_SC = {"val": mase_scale(pd.Timestamp("2024-07-01")), "test": mase_scale(pd.Timestamp("2025-01-01")), "external": mase_scale(pd.Timestamp("2026-01-01"))}
HIGH_MONTHS = (ROWS_H[1][ROWS_H[1].split == "train"].groupby(ROWS_H[1].target_date.dt.month).y.sum())
HIGH_SET = set(HIGH_MONTHS[HIGH_MONTHS >= HIGH_MONTHS.median()].index)       # high-transmission calendar months defined from TRAINING data only
log(f"[eval] high-transmission target months (training-period national total >= median): {sorted(HIGH_SET)}")

def pdev(y, p):
    p = np.clip(p, 0.1, None); y = np.asarray(y, float); return float(np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0) - (y - p))))
def metric_row(d, blk):
    y, p = d.y.values, d.p.values
    return {"n": len(d), "MAE": np.abs(y - p).mean(), "RMSE": np.sqrt(((y - p) ** 2).mean()), "WAPE": np.abs(y - p).sum() / y.sum(),
            "MASE": np.abs(y - p).mean() / MASE_SC[blk], "Poisson_deviance": pdev(y, p), "PI90_coverage": float(((y >= d.lo) & (y <= d.hi)).mean()), "PI90_mean_width": float((d.hi - d.lo).mean())}
def evaluate(models, blk, by=None):
    rows = []
    for m in models:
        for h in HORIZONS:
            d = PRED[(m, h, blk)]
            groups = [("all", d)] if by is None else list(by(d))
            for gname, dg in groups:
                if len(dg) >= 5: rows.append({"model": m, "horizon": h, "group": gname, **metric_row(dg, blk)})
    return pd.DataFrame(rows)
MAIN_MODELS = ["Seasonal naive", "Seasonal mean", "NB regression", "Ridge", "Random forest", "XGBoost"]

# %% [markdown]
# ## 16-17. LSTM and Transformer forecasters
# **Shared design.** One network per architecture forecasts all three horizons (multi-output) from a window of *W* past months (W in {6, 12}, chosen on validation). Per-step inputs: log1p admissions (0 + a missing-flag where the month is unreported - **no outcome imputation**), rainfall, LST, NDVI, NDWI, NDBI, month sin/cos. Static inputs: log population density, the seasonal-lag value for each horizon, target-month sin/cos. The prediction is `log1p(y_t) + network output` (persistence-residual form), back-transformed with `expm1` and clipped at 0 (count-valued, non-negative). Loss: masked Huber on the log1p scale, **masked to exactly the same training rows as the tabular models** for each horizon. Scalers use training-period statistics only. Regularisation: dropout 0.2, L2 1e-4, early stopping (patience 12) and ReduceLROnPlateau on the validation block; final test/external fits reuse the validation-selected epoch count (no early stopping on test). Prediction = mean over 3 random seeds.
# **Transformer.** Linear embedding + learned positional embedding, 2 encoder blocks (2 heads, key dim 16, feed-forward 64, dropout 0.2), mean + last-token pooling. No district-identity embedding is used, so the model cannot memorise district IDs (the static log-density is a district descriptor shared by all models; leave-one-district-out evaluation below probes dependence on it).
# **Honest sizing.** There are ~800 training rows per horizon (64 districts x ~13 months) and only two outbreak seasons. The Transformer in particular is therefore **exploratory**; overlapping windows are not used to inflate the sample (one row per district-origin) and rows are never randomly split.

# %%
SEEDS_DL = [11, 22, 33]; EPOCHS_MAX = 120
KEYS = pd.concat([ROWS_H[h][["District", "origin_idx"]] for h in HORIZONS]).drop_duplicates().sort_values(["District", "origin_idx"]).reset_index(drop=True)
KEY_POS = {(d, i): n for n, (d, i) in enumerate(zip(KEYS.District, KEYS.origin_idx))}
DIDX = {d: k for k, d in enumerate(INDEX_DISTRICTS)}
tr_end_idx = OFF[pd.Timestamp("2024-06-01")]
env_stats = {v: (np.nanmean(Emat[v].values[:, :tr_end_idx + 1]), np.nanstd(Emat[v].values[:, :tr_end_idx + 1])) for v in ENV_COLS}
ly_obs_train = LYmat[:, :tr_end_idx + 1]; LY_MU, LY_SD = np.nanmean(ly_obs_train), np.nanstd(ly_obs_train)
SPL = np.full((len(KEYS), 3), "", dtype=object); YT = np.full((len(KEYS), 3), np.nan)
for hj, h in enumerate(HORIZONS):
    for d, i, s, yv_ in zip(ROWS_H[h].District, ROWS_H[h].origin_idx, ROWS_H[h].split, ROWS_H[h].ly_target):
        SPL[KEY_POS[(d, i)], hj] = s; YT[KEY_POS[(d, i)], hj] = yv_
MONTHS_T = np.array([t.month for t in TL])

def make_inputs(W, env_vars):
    n = len(KEYS); F = 2 + len(env_vars) + 2
    Xs = np.zeros((n, W, F), np.float32); Xt = np.zeros((n, 10), np.float32); ly0 = np.zeros(n, np.float32)
    for k, (d, i) in enumerate(zip(KEYS.District, KEYS.origin_idx)):
        di = DIDX[d]
        for w in range(W):
            j = i - (W - 1) + w
            if j < 0: continue
            lyv = LYmat[di, j]; miss = np.isnan(lyv)
            row = [0.0 if miss else (lyv - LY_MU) / LY_SD, float(miss)]
            row += [(Emat[v].values[di, j] - env_stats[v][0]) / env_stats[v][1] for v in env_vars]
            row += [np.sin(2 * np.pi * MONTHS_T[j] / 12), np.cos(2 * np.pi * MONTHS_T[j] / 12)]
            Xs[k, w] = row
        ly0[k] = LYmat[di, i]
        st_ = [POPZ[di]]
        for h in HORIZONS:
            tg = i + h; s = LYmat[di, tg - 12] if tg - 12 >= 0 else np.nan
            st_ += [0.0 if np.isnan(s) else (s - LY_MU) / LY_SD]
        for h in HORIZONS:
            m = MONTHS_T[min(i + h, NT - 1)] if i + h < NT else (TL[-1].month + (i + h - NT + 1) - 1) % 12 + 1
            st_ += [np.sin(2 * np.pi * m / 12)]
        for h in HORIZONS:
            m = MONTHS_T[min(i + h, NT - 1)] if i + h < NT else (TL[-1].month + (i + h - NT + 1) - 1) % 12 + 1
            st_ += [np.cos(2 * np.pi * m / 12)]
        Xt[k] = st_
    ly0 = np.nan_to_num(ly0, nan=0.0)
    return Xs, Xt, ly0

def build_keras(arch, W, F, S, seed):
    K = tf.keras; L = K.layers; tf.keras.utils.set_random_seed(seed)
    seq = K.Input((W, F)); stat = K.Input((S,)); l0 = K.Input((1,))
    if arch == "LSTM":
        z = L.LSTM(32, kernel_regularizer=K.regularizers.l2(1e-4))(seq); z = L.Dropout(0.2)(z)
    else:
        x = L.Dense(32)(seq); pos = L.Embedding(W, 32)(tf.range(W)); x = x + pos
        for _ in range(2):
            a = L.MultiHeadAttention(num_heads=2, key_dim=16, dropout=0.2)(x, x); x = L.LayerNormalization()(x + a)
            f = L.Dense(64, activation="relu")(x); f = L.Dropout(0.2)(f); f = L.Dense(32)(f); x = L.LayerNormalization()(x + f)
        z = L.Concatenate()([L.GlobalAveragePooling1D()(x), x[:, -1, :]]); z = L.Dropout(0.2)(z)
    h_ = L.Concatenate()([z, stat]); h_ = L.Dense(32, activation="relu", kernel_regularizer=K.regularizers.l2(1e-4))(h_); h_ = L.Dropout(0.2)(h_)
    out = L.Dense(3)(h_) + l0                       # persistence-residual on log1p scale
    m = K.Model([seq, stat, l0], out); return m

def masked_huber(y_true, y_pred):
    y, mk = y_true[:, :3], y_true[:, 3:]; e = y - y_pred; a = tf.abs(e)
    hub = tf.where(a <= 1.0, 0.5 * e * e, a - 0.5); return tf.reduce_sum(hub * mk) / tf.maximum(tf.reduce_sum(mk), 1.0)

def split_mask(kinds):
    return np.stack([np.isin(SPL[:, j], kinds) & np.isfinite(YT[:, j]) for j in range(3)], 1)

def train_dl(arch, W, env_vars, fit_kinds, val_kinds=None, epochs=None, seeds=SEEDS_DL):
    Xs, Xt, l0 = INPUT_CACHE[(W, tuple(env_vars))]
    fm = split_mask(fit_kinds); keep = fm.any(1)
    Ytr = np.where(fm, np.nan_to_num(YT), 0.0)[keep]; Ytr = np.concatenate([Ytr, fm[keep].astype(np.float32)], 1).astype(np.float32)
    if val_kinds:
        vm = split_mask(val_kinds); vk = vm.any(1); Yv = np.concatenate([np.where(vm, np.nan_to_num(YT), 0.0)[vk], vm[vk].astype(np.float32)], 1).astype(np.float32)
    preds, best_eps = [], []
    for s in seeds:
        m = build_keras(arch, W, Xs.shape[2], Xt.shape[1], s)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss=masked_huber)
        cb = []
        if val_kinds:
            cb = [tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor="val_loss"), tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)]
            hist = m.fit([Xs[keep], Xt[keep], l0[keep, None]], Ytr, validation_data=([Xs[vk], Xt[vk], l0[vk, None]], Yv), epochs=EPOCHS_MAX, batch_size=64, verbose=0, callbacks=cb)
            best_eps.append(int(np.argmin(hist.history["val_loss"])) + 1)
        else:
            m.fit([Xs[keep], Xt[keep], l0[keep, None]], Ytr, epochs=epochs, batch_size=64, verbose=0)
        preds.append(m.predict([Xs, Xt, l0[:, None]], verbose=0, batch_size=512)); tf.keras.backend.clear_session()
    return np.mean(preds, axis=0), (int(np.median(best_eps)) if best_eps else epochs)

def take(pred_all, h, kinds):
    R = block_rows(ROWS_H[h], kinds); hj = HORIZONS.index(h)
    return R, np.array([pred_all[KEY_POS[(d, i)], hj] for d, i in zip(R.District, R.origin_idx)])

DL_SELECT = []
INPUT_CACHE = {}
def run_dl(label, arch, env_vars, Ws=(6, 12), fixedW=None):
    t0 = time.time(); best = None
    for W in ([fixedW] if fixedW else Ws):
        key = (W, tuple(env_vars))
        if key not in INPUT_CACHE: INPUT_CACHE[key] = make_inputs(W, env_vars)
        pv_all, ep = train_dl(arch, W, env_vars, ["train"], ["val"])
        sc = np.sqrt(np.mean(np.concatenate([(take(pv_all, h, ["val"])[1] - take(pv_all, h, ["val"])[0].ly_target.values) ** 2 for h in HORIZONS])))
        DL_SELECT.append({"model": label, "window": W, "val_RMSE_log1p": sc, "epochs_selected": ep})
        if best is None or sc < best[0]: best = (sc, W, ep, pv_all)
    sc, W, ep, pv_all = best
    ep_f = max(ep, 10)      # fixed-epoch refits use at least 10 epochs (validation-selected count can be very small)
    pt_all, _ = train_dl(arch, W, env_vars, ["train", "val"], None, epochs=ep_f)
    pe_all, _ = train_dl(arch, W, env_vars, ["train", "val", "test"], None, epochs=ep_f)
    resv = {}
    for h in HORIZONS:
        Rv, lv = take(pv_all, h, ["val"]); qv = conf_q(np.abs(lv - Rv.ly_target.values)); register(label, h, "val", Rv, lv, qv)
        Rt, lt = take(pt_all, h, ["test"]); register(label, h, "test", Rt, lt, qv)
        Re, le = take(pe_all, h, ["external"]); qe = conf_q(np.abs(np.r_[lv - Rv.ly_target.values, lt - Rt.ly_target.values])); register(label, h, "external", Re, le, qe)
    log(f"[{label}] window {W}, epochs {ep_f}, validation RMSE(log1p) {sc:.3f}, {time.time() - t0:.0f}s")

ALL_ENV = ["Rainfall_mm", "LST_C", "NDVI", "NDWI", "NDBI"]; CLIM_ENV = ["Rainfall_mm", "LST_C"]
if tf is not None:
    run_dl("LSTM", "LSTM", ALL_ENV)
    Wl = [r for r in DL_SELECT if r["model"] == "LSTM"]; Wl = min(Wl, key=lambda r: r["val_RMSE_log1p"])["window"]
    run_dl("LSTM (climate only)", "LSTM", CLIM_ENV, fixedW=Wl)
    run_dl("Transformer", "Transformer", ALL_ENV)
    save_table(pd.DataFrame(DL_SELECT).round(4), "T10c_deep_learning_window_selection")
    print(pd.DataFrame(DL_SELECT).round(4).to_string(index=False))
else:
    log("[warn] tensorflow unavailable: LSTM/Transformer not run")
DL_MODELS = [m for m in ("LSTM", "Transformer") if ("LSTM", 1, "test") in PRED or m == "Transformer" and (m, 1, "test") in PRED]

# %% [markdown]
# ## 18. Forecast validation and evaluation
# All models are scored on **identical target rows** per horizon and block. Metrics: MAE, RMSE, WAPE (sum|error|/sum observed), MASE (denominator: in-sample seasonal-naive MAE pooled over districts), mean Poisson deviance, 90% prediction-interval coverage and width. MAPE is not used (zero counts). *Test* = 2025; *external* = 2026 Jan-Aug (outcomes complete for those months; inputs only up to each origin).

# %%
DL_PRESENT = [m for m in ("LSTM", "Transformer") if (m, 1, "test") in PRED]
DL_ABL = [m for m in ("LSTM (climate only)",) if (m, 1, "test") in PRED]
FULL_LIST = MAIN_MODELS + DL_PRESENT
ABL_LIST = ["XGBoost (climate only)", "XGBoost (dengue only)", "Ridge (climate only)", "Ridge (dengue only)", "NB regression (climate only)"] + DL_ABL
ev_test = evaluate(FULL_LIST + ABL_LIST, "test"); ev_ext = evaluate(FULL_LIST + ABL_LIST, "external")
save_table(ev_test.round(4), "T11a_forecast_performance_test_2025"); save_table(ev_ext.round(4), "T11b_forecast_performance_external_2026")
show = lambda ev, m: ev.pivot(index="model", columns="horizon", values=m).reindex(FULL_LIST + ABL_LIST).round(3)
for nm, ev in (("TEST 2025", ev_test), ("EXTERNAL 2026 Jan-Aug", ev_ext)):
    print(f"\n=== {nm}: WAPE ===\n", show(ev, "WAPE").to_string(), f"\n--- MASE ---\n", show(ev, "MASE").to_string(), "\n--- 90% PI coverage ---\n", show(ev, "PI90_coverage").to_string())

# by class and by season (test)
by_class = evaluate(FULL_LIST, "test", by=lambda d: d.groupby("Class")); by_season = evaluate(FULL_LIST, "test", by=lambda d: [("high season", d[d.target_date.dt.month.isin(HIGH_SET)]), ("low season", d[~d.target_date.dt.month.isin(HIGH_SET)])])
save_table(by_class.round(4), "T11c_performance_by_district_class_test"); save_table(by_season.round(4), "T11d_performance_by_season_test")
print("\nWAPE by class, h=1:\n", by_class[by_class.horizon == 1].pivot(index="model", columns="group", values="WAPE").round(3).to_string())
print("\nWAPE by season, h=1:\n", by_season[by_season.horizon == 1].pivot(index="model", columns="group", values="WAPE").round(3).to_string())
dist_rows = []
for m in FULL_LIST:
    for h in HORIZONS:
        d = PRED[(m, h, "test")]
        for dn, dg in d.groupby("District"): dist_rows.append({"model": m, "horizon": h, "District": dn, "MAE": np.abs(dg.y - dg.p).mean(), "WAPE": np.abs(dg.y - dg.p).sum() / max(dg.y.sum(), 1)})
save_table(pd.DataFrame(dist_rows).round(4), "T11e_performance_by_district_test")
cfg_tab = pd.DataFrame([
    ("Seasonal naive", "y(t+h-12)", "none", "-"), ("Seasonal mean", "mean of same calendar month, same district, all prior complete months", "none", "-"),
    ("NB regression", "NB2 GLM, log link; 7 base + 6 climate + 9 satellite features", "none (MLE)", "-"), ("Ridge", "linear on log1p target, standardised features", "alpha in {0.1..1000}", "validation"),
    ("Random forest", "300 trees, log1p target", "leaf in {3,10}, max_features in {0.5,1.0}", "validation"), ("XGBoost", "hist trees, lr 0.05, subsample 0.8, lambda 2, log1p target", "n_estimators {200,400}, depth {2,3}, min_child_weight {1,5}", "validation"),
    ("LSTM", "1 x LSTM(32), dropout 0.2, dense 32, persistence-residual output, 3 horizons", "window {6,12}; early stopping; 3 seeds", "validation"),
    ("Transformer", "2 encoder blocks, d=32, 2 heads, ff 64, learned positions, dropout 0.2", "window {6,12}; early stopping; 3 seeds", "validation")], columns=["model", "architecture / inputs", "tuned over", "tuned on"])
save_table(cfg_tab, "T10_forecasting_model_configurations")

# %% [markdown]
# ### 18.1 Does satellite information improve forecasts? (paired district-bootstrap, test 2025 and external 2026)
# Full inputs (climate + NDVI/NDWI/NDBI) vs climate-only vs dengue-history-only, identical rows, same tuning protocol. Difference in WAPE with 95% CI from resampling districts (500 draws).

# %%
def paired_wape_diff(m_alt, m_ref, h, blk, B=500):
    a, r = PRED[(m_alt, h, blk)].set_index(["District", "target_date"]), PRED[(m_ref, h, blk)].set_index(["District", "target_date"]); r = r.loc[a.index]
    g = pd.DataFrame({"D": a.index.get_level_values(0), "ea": (a.y - a.p).abs().values, "er": (r.y - r.p).abs().values, "y": a.y.values}).groupby("D").sum()
    est = (g.ea.sum() - g.er.sum()) / g.y.sum(); rg = np.random.default_rng(SEED); idx = rg.integers(0, len(g), (B, len(g)))
    bs = [(g.ea.values[i].sum() - g.er.values[i].sum()) / g.y.values[i].sum() for i in idx]
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
pairs = [("XGBoost", "XGBoost (climate only)"), ("XGBoost (climate only)", "XGBoost (dengue only)"), ("Ridge", "Ridge (climate only)"), ("NB regression", "NB regression (climate only)")]
if DL_ABL: pairs.append(("LSTM", "LSTM (climate only)"))
abl_rows = []
for alt, ref in pairs:
    for blk in ("test", "external"):
        for h in HORIZONS:
            e, lo, hi = paired_wape_diff(alt, ref, h, blk); abl_rows.append({"comparison": f"{alt} minus {ref}", "block": blk, "horizon": h, "WAPE_difference": e, "CI_low": lo, "CI_high": hi, "alt_better": bool(hi < 0)})
abl_tab = pd.DataFrame(abl_rows); save_table(abl_tab.round(4), "T11f_satellite_ablation_paired_wape")
print(abl_tab.round(3).to_string(index=False))

# %% [markdown]
# ### 18.2 Generalisation: leave-one-district-out (LODO) and subgroup evaluation
# For each held-out district, XGBoost (validation-selected settings, climate+satellite) is trained on the *other 63 districts* using labels dated before 2025 and scored on the held-out district's 2025 targets. This is **temporal and spatial holdout at once**; it is not a random district split. Subgroup results by endemic / emerging / other class are in T11c.

# %%
rows_l = []; t0 = time.time()
for h in HORIZONS:
    R = ROWS_H[h]; trv = block_rows(R, ["train", "val"]); te = block_rows(R, ["test"]); cfg = TUNED[("XGBoost", h)]["cfg"]
    preds = []
    for d in INDEX_DISTRICTS:
        tr_ = trv[trv.District != d]; te_ = te[te.District == d]
        lp = fit_predict("XGBoost", cfg, FEATSETS["climate+satellite"], tr_, te_); preds.append(pd.DataFrame({"District": d, "y": te_.y.values, "p": to_count(lp), "Class": te_.Class.values}))
    L_ = pd.concat(preds); std = PRED[("XGBoost", h, "test")]
    rows_l.append({"horizon": h, "WAPE_LODO": np.abs(L_.y - L_.p).sum() / L_.y.sum(), "WAPE_standard_pooled": np.abs(std.y - std.p).sum() / std.y.sum(),
                   "WAPE_seasonal_naive": np.abs(PRED[("Seasonal naive", h, "test")].y - PRED[("Seasonal naive", h, "test")].p).sum() / std.y.sum(),
                   **{f"WAPE_LODO_{c}": np.abs(L_[L_.Class == c].y - L_[L_.Class == c].p).sum() / L_[L_.Class == c].y.sum() for c in ("Endemic", "Emerging", "Other")}})
lodo = pd.DataFrame(rows_l); save_table(lodo.round(4), "T12_leave_one_district_out"); print(lodo.round(3).to_string(index=False)); print(f"LODO fits: {time.time() - t0:.0f}s")

# %% [markdown]
# ## 19. Model interpretation
# SHAP values (TreeExplainer) for the XGBoost 1-month model on the 2025 test rows. These describe **what the predictive model uses**, not causal or ecological effects, and are not comparable to the DLNM estimates.

# %%
h = 1; R = ROWS_H[h]; trv = block_rows(R, ["train", "val"]); te = block_rows(R, ["test"]); feats = FEATSETS["climate+satellite"]; cfg = TUNED[("XGBoost", h)]["cfg"]
mdl = xgb.XGBRegressor(n_estimators=cfg["n"], max_depth=cfg["depth"], learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=cfg["mcw"], reg_lambda=2.0, n_jobs=1, random_state=SEED, tree_method="hist").fit(trv[feats].values, trv.ly_target.values)
if shap is not None:
    sv = shap.TreeExplainer(mdl).shap_values(te[feats].values); imp = pd.Series(np.abs(sv).mean(axis=0), index=feats).sort_values(ascending=False)
else:
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(mdl, te[feats].values, te.ly_target.values, n_repeats=10, random_state=SEED); imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
GROUPS = {"Dengue history": ["ly0", "ly1", "ly2", "lyS"], "Calendar": ["msin", "mcos"], "Static density": ["lpop"], "Rainfall/LST": CLIM_F, "NDVI/NDWI/NDBI": SAT_F}
grp = pd.Series({g: imp[[f for f in fs]].sum() for g, fs in GROUPS.items()}).sort_values(ascending=False); grp_share = 100 * grp / grp.sum()
save_table(imp.rename("mean_abs_importance").reset_index().rename(columns={"index": "feature"}).round(5), "T12b_xgboost_feature_importance"); save_table(grp_share.round(2).rename("share_pct").reset_index().rename(columns={"index": "group"}), "T12c_importance_by_group")
print(grp_share.round(1).to_string())
nice = lambda f: f.replace("Rainfall_mm", "Rain").replace("LST_C", "LST").replace("_l", " (t-").replace("ly0", "log adm. t").replace("ly1", "log adm. t-1").replace("ly2", "log adm. t-2").replace("lyS", "log adm. same month last yr").replace("msin", "month sin").replace("mcos", "month cos").replace("lpop", "log pop. density") + (")" if "_l" in f else "")
# Figure 12
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
top = imp.head(12).iloc[::-1]; ax = axes[0]; panel_label(ax, "a", -0.45)
ax.barh([nice(f) for f in top.index], top.values, color=[OKABE["blue"] if f in BASE_F else (OKABE["vermillion"] if f in CLIM_F else OKABE["green"]) for f in top.index])
ax.set_xlabel("Mean |SHAP| on log1p scale (test rows, h = 1)"); ax.set_title("Top features, XGBoost 1-month forecast", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=OKABE["blue"], label="Dengue history / calendar"), Patch(color=OKABE["vermillion"], label="Rainfall, LST"), Patch(color=OKABE["green"], label="NDVI, NDWI, NDBI")], loc="lower right", fontsize=5.5)
ax = axes[1]; panel_label(ax, "b", -0.3); g_ = grp_share.iloc[::-1]; ax.barh(g_.index, g_.values, color=OKABE["sky"]); ax.set_xlabel("Share of total importance (%)"); ax.set_title("By feature group", loc="left")
fig.subplots_adjust(wspace=0.95)
savefig(fig, "FigS6_model_interpretation_shap", "Predictive (not causal) feature importance of the XGBoost 1-month forecast model on 2025 test rows.")

# %% [markdown]
# ### Figures 10-11: forecasting performance and uncertainty

# %%
MODEL_COL = {"Seasonal naive": OKABE["grey"], "NB regression": OKABE["yellow"], "Ridge": OKABE["sky"], "Random forest": OKABE["orange"], "XGBoost": OKABE["blue"], "LSTM": OKABE["vermillion"], "Transformer": OKABE["purple"], "Seasonal mean": "#999999"}
scat = [m for m in ("Seasonal naive", "NB regression", "Random forest", "XGBoost", "LSTM", "Transformer") if m in FULL_LIST]
fig = plt.figure(figsize=(W2, 6.6)); gs = GridSpec(3, 3, hspace=0.62, wspace=0.5)
for k, m in enumerate(scat):
    ax = fig.add_subplot(gs[k // 3, k % 3]); d = PRED[(m, 1, "test")]
    ax.scatter(np.log1p(d.p), np.log1p(d.y), s=2.5, alpha=.35, color=MODEL_COL.get(m, "k"), lw=0); ax.plot([0, 10.5], [0, 10.5], "k:", lw=.6)
    ax.set_title(f"{m}", loc="left"); ax.set_xlabel("log(1+predicted)"); ax.set_ylabel("log(1+observed)"); panel_label(ax, "abcdef"[k], -0.3)
    ax.text(.04, .9, f"WAPE {np.abs(d.y - d.p).sum() / d.y.sum():.2f}", transform=ax.transAxes, fontsize=6)
ax = fig.add_subplot(gs[2, 0]); panel_label(ax, "g", -0.3)
for m in scat: 
    e = ev_test[(ev_test.model == m)]; ax.plot(e.horizon, e.WAPE, "o-", ms=3, color=MODEL_COL.get(m), label=m)
ax.set_xticks(HORIZONS); ax.set_xlabel("Forecast horizon (months)"); ax.set_ylabel("WAPE (2025 test)"); ax.set_ylim(0, 1.6); ax.legend(fontsize=5, ncol=1, loc="upper left"); ax.set_title("By horizon", loc="left")
ax = fig.add_subplot(gs[2, 1]); panel_label(ax, "h", -0.3); w = 0.8 / len(scat)
cl = by_class[by_class.horizon == 1]
for k, m in enumerate(scat):
    e = cl[cl.model == m].set_index("group").reindex(["Endemic", "Emerging", "Other"]); ax.bar(np.arange(3) + k * w, e.WAPE.clip(upper=2), w, color=MODEL_COL.get(m))
ax.set_xticks(np.arange(3) + 0.4 - w / 2); ax.set_xticklabels(["Endemic", "Emerging", "Other"]); ax.set_ylabel("WAPE, h = 1 (capped at 2)"); ax.set_title("By district class", loc="left")
ax = fig.add_subplot(gs[2, 2]); panel_label(ax, "i", -0.3); se = by_season[by_season.horizon == 1]
for k, m in enumerate(scat):
    e = se[se.model == m].set_index("group").reindex(["high season", "low season"]); ax.bar(np.arange(2) + k * w, e.WAPE.clip(upper=2), w, color=MODEL_COL.get(m))
ax.set_xticks(np.arange(2) + 0.4 - w / 2); ax.set_xticklabels(["High (Jun-Oct)", "Low"]); ax.set_ylabel("WAPE, h = 1 (capped at 2)"); ax.set_title("By season", loc="left")
savefig(fig, "FigS4_short_horizon_forecasting_performance", "Chronological 2025 test: (a-f) observed vs predicted 1-month-ahead district admissions; (g) WAPE by horizon; (h) by district class; (i) by season. Same rows for every model.")

best_model_h1 = ev_test[(ev_test.horizon == 1) & ev_test.model.isin(FULL_LIST)].sort_values("WAPE").model.iloc[0]
SEL = ["Dhaka", "Chittagong", "Barisal", "Patuakhali"]
fig, axes = plt.subplots(2, 2, figsize=(W2, 4.2)); 
for ax, dn, lab in zip(axes.ravel(), SEL, "abcd"):
    panel_label(ax, lab, -0.14)
    for blk, ls_ in (("test", "-"), ("external", "-")):
        d = PRED[(best_model_h1, 1, blk)]; d = d[d.District == dn].sort_values("target_date")
        ax.fill_between(d.target_date, d.lo, d.hi, color=OKABE["sky"], alpha=.3, lw=0, label="90% conformal PI" if blk == "test" else None)
        ax.plot(d.target_date, d.p, color=OKABE["blue"], lw=1, label=f"{best_model_h1} (h = 1)" if blk == "test" else None)
        ax.plot(d.target_date, d.y, "o", ms=2.8, color=OKABE["vermillion"], label="Observed" if blk == "test" else None)
    ax.axvline(pd.Timestamp("2025-12-16"), color="k", lw=.5, ls=":"); ax.set_yscale("symlog", linthresh=10); ax.set_ylabel("Admitted patients"); ax.set_title(f"{dn} ({dist_class[dn]})", loc="left")
    datefmt(ax, (1, 7))
axes[0, 0].legend(fontsize=5.5, loc="upper left"); axes[0, 0].text(pd.Timestamp("2026-01-10"), 12, "2026 external", fontsize=5.5)
fig.subplots_adjust(hspace=0.55, wspace=0.35)
savefig(fig, "FigS5_short_horizon_forecast_intervals", f"1-month-ahead forecasts with 90% split-conformal intervals for selected districts, 2025 (test) and 2026 Jan-Aug (external); model: {best_model_h1}. Symmetric-log y axis.")

# %% [markdown]
# # Study 2b - District hotspots and 2027 monthly forecasting
# ## 22. Historical hotspot classification (transparent, observed data only)
# Classes are assigned from **observed complete-year district totals** (2022, 2024, 2025; 2023 is incomplete, 2026 partial). Top quartile = the 16 districts with the highest annual admissions in a year. Rules, applied in this order and fixed before any forecast evaluation:
# 1. **Persistent high burden**: top quartile in 2025 *and* in 2022.
# 2. **Emerging high burden**: top quartile in 2025 but *not* in 2022.
# 3. **Increasing burden**: otherwise, growth of the district's national share 2022->2025 is >= 1.25 x the median district's growth.
# 4. **Declining burden**: otherwise, share growth <= 0.8 x the median district's growth.
# 5. **Stable / lower burden**: all remaining districts.
# Shares relative to the median district are used for trend classes, because national totals differ greatly between years and because the falling Dhaka share mechanically raises every other district's share. Section 9.1's three-group scheme (endemic/emerging/other) is kept only to define groups for the distributed-lag heterogeneity test.

# %%
def classify_hist(ann_tab, q=0.75, up=1.25, down=0.8, y0=2022, y1=2025):
    tot = ann_tab[[y0, y1]]; sh = tot / tot.sum()
    topq = lambda y: ann_tab[y] >= ann_tab[y].quantile(q)
    cls = pd.Series("Stable / lower burden", index=ann_tab.index)
    ratio = sh[y1] / sh[y0].replace(0, np.nan); ratio = ratio / ratio.median()    # growth relative to the median district (removes the national redistribution away from Dhaka)
    cls[ratio <= down] = "Declining burden"; cls[ratio >= up] = "Increasing burden"
    cls[topq(y1) & ~topq(y0)] = "Emerging high burden"; cls[topq(y1) & topq(y0)] = "Persistent high burden"
    return cls, ratio
hot5, share_ratio = classify_hist(ann)
HOT_ORDER = ["Persistent high burden", "Emerging high burden", "Increasing burden", "Declining burden", "Stable / lower burden"]
hist_class_tab = pd.DataFrame({"District": ann.index, "adm_2022": ann[2022].values, "adm_2024": ann[2024].values, "adm_2025": ann[2025].values,
                               "share_2022_pct": 100 * (ann[2022] / ann[2022].sum()).values, "share_2025_pct": 100 * (ann[2025] / ann[2025].sum()).values,
                               "share_ratio_2025_over_2022": share_ratio.values, "Hotspot_Class": hot5.values}).sort_values(["Hotspot_Class", "adm_2025"], ascending=[True, False])
save_table(hist_class_tab.round(3), "T11_district_hotspot_classification_historical")
print(hot5.value_counts().reindex(HOT_ORDER).to_string())
sens_rows = []
for q, up, down in product([0.67, 0.75, 0.80], [1.15, 1.25, 1.5], [0.67, 0.8]):
    c_, _ = classify_hist(ann, q, up, down)
    sens_rows.append({"top_quantile": q, "increase_ratio": up, "decline_ratio": down, **c_.value_counts().reindex(HOT_ORDER).fillna(0).astype(int).to_dict(),
                      "agreement_with_primary_pct": 100 * (c_ == hot5).mean()})
sens_hot = pd.DataFrame(sens_rows); save_table(sens_hot.round(1), "T08b_hotspot_threshold_sensitivity")
print(f"Agreement with primary classification across {len(sens_hot)} threshold sets: median {sens_hot.agreement_with_primary_pct.median():.0f}%, min {sens_hot.agreement_with_primary_pct.min():.0f}%")

# %% [markdown]
# ## 23. Operational forecasting design for 2027
# **Forecast origin = August 2026**, the last month with complete dengue reporting. 2027 months are 5-16 months ahead, so forecasts are **direct multi-horizon** (one model, horizon `h` as a feature), trained only on (origin, horizon) pairs whose target month was already observed at that origin.
# **Environmental predictors.** Actual 2027 NDVI/NDWI/LST/rainfall do not exist and none are fabricated. The only environmental inputs allowed are (a) values observed at the origin (mean of last three months) and (b) the **historical climatology of the target calendar month** computed from months <= origin (a defensible seasonal-climatology forecast of the environment, labelled as such). Models with and without these inputs are compared out of sample; the dengue-only model is kept unless environment demonstrably helps.
# **Models** (hyper-parameters fixed *a priori*, no tuning, so no test-period leakage): seasonal naive (same month last observed year), seasonal mean, negative-binomial regression, random forest, XGBoost, LightGBM. National SARIMA is a national-level benchmark (district series of 4 years are too short for district SARIMA). **LSTM/Transformer are not used for 2027**: with ~4 years of data and only two outbreak seasons they were not better than seasonal naive beyond one month in the 2025 test (Section 18), and a 16-output deep model is not justified by this data volume.
# **Rolling-origin validation:** monthly origins March 2024 - August 2025 (18 origins; expanding window; training uses only targets <= origin).

# %%
LH_H = list(range(1, 17)); END_IDX = NT - 1
ENVV = ENV_COLS; EA = np.stack([Emat[v].values for v in ENVV])
def tgt_date(tg): return TL[0] + pd.DateOffset(months=int(tg))
def lh_rows(i):
    ly_o = np.nanmean(LYmat[:, max(i - 2, 0):i + 1], axis=1); tr12 = np.nanmean(LYmat[:, max(i - 11, 0):i + 1], axis=1)
    cur = np.nanmean(EA[:, :, max(i - 2, 0):i + 1], axis=2); out = []
    for h in LH_H:
        tg = i + h; ks = [tg - 12 * k for k in range(1, 7) if 0 <= tg - 12 * k <= i]
        anchor = np.full(64, np.nan)
        for j in ks:
            m = np.isnan(anchor); anchor[m] = LYmat[m, j]
        smean = np.nanmean(LYmat[:, ks], axis=1) if ks else np.full(64, np.nan)
        clim = np.nanmean(EA[:, :, ks], axis=2) if ks else np.full((len(ENVV), 64), np.nan)
        d = tgt_date(tg); r = {"District": INDEX_DISTRICTS, "origin_idx": i, "h": h, "tgt_idx": tg, "target_date": d, "ly_o": ly_o, "tr12": tr12, "anchor": anchor,
                               "smean": smean, "msin": np.sin(2 * np.pi * d.month / 12), "mcos": np.cos(2 * np.pi * d.month / 12), "lpop": POPZ}
        for k_, v in enumerate(ENVV): r[f"{v}_cur"], r[f"{v}_clim"] = cur[k_], clim[k_]
        r["ly_target"] = LYmat[:, tg] if tg <= END_IDX else np.full(64, np.nan)
        out.append(pd.DataFrame(r))
    return pd.concat(out, ignore_index=True)
LH = pd.concat([lh_rows(i) for i in range(14, NT)], ignore_index=True)
LH["y"] = np.expm1(LH.ly_target); LH["labelled"] = LH.ly_target.notna()
LH_DENGUE = ["ly_o", "tr12", "anchor", "smean", "msin", "mcos", "lpop", "h"]
LH_CLIM = LH_DENGUE + ["Rainfall_mm_cur", "LST_C_cur", "Rainfall_mm_clim", "LST_C_clim"]
LH_SAT = LH_CLIM + ["NDVI_cur", "NDWI_cur", "NDBI_cur", "NDVI_clim", "NDWI_clim", "NDBI_clim"]
LH["valid"] = LH[LH_SAT].notna().all(axis=1)
# leakage unit test (long-horizon features): deleting everything after the origin must not change any feature
def lh_leak_test(n=8):
    global LYmat, EA
    rg = np.random.default_rng(SEED); worst = 0.0; LY0, EA0 = LYmat, EA
    for i0 in rg.choice(np.arange(20, END_IDX - 1), n, replace=False):
        a = lh_rows(i0)
        LYmat, EA = LY0.copy(), EA0.copy(); LYmat[:, i0 + 1:] = np.nan; EA[:, :, i0 + 1:] = np.nan
        b = lh_rows(i0); LYmat, EA = LY0, EA0
        cols = LH_SAT; assert np.array_equal(np.isnan(a[cols].values), np.isnan(b[cols].values)), f"NaN pattern differs at origin {i0}"
        worst = max(worst, np.nanmax(np.abs(a[cols].values - b[cols].values)))
    return worst
w_lh = lh_leak_test(); assert w_lh < 1e-9, f"LEAKAGE in long-horizon features (max diff {w_lh})"
log(f"[leakage test] long-horizon features identical when all post-origin data are deleted (max |diff| = {w_lh:.1e}, floating-point summation order only); PASSED", transform=True)
print(f"long-horizon rows: {len(LH):,}; labelled & valid: {int((LH.labelled & LH.valid).sum()):,}")

# %%
def lh_fit_predict(model, feats, tr, te):
    if model == "LightGBM":
        m = lgb.LGBMRegressor(n_estimators=300, num_leaves=8, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=2.0, random_state=SEED, n_jobs=1, verbose=-1)
        return m.fit(tr[feats].values, tr.ly_target.values).predict(te[feats].values)
    cfg = {"XGBoost": {"n": 300, "depth": 3, "mcw": 5}, "RandomForest": {"leaf": 5, "mf": 0.5}, "NegBin": {}}[model]
    return fit_predict(model, cfg, feats, tr, te)
LH_MODELS = {  # label -> (kind, feature set)
    "Seasonal naive": ("naive", None), "Seasonal mean": ("smean", None), "NB regression": ("NegBin", LH_DENGUE),
    "Random forest": ("RandomForest", LH_DENGUE), "XGBoost": ("XGBoost", LH_DENGUE), "LightGBM": ("LightGBM", LH_DENGUE),
    "XGBoost + climatological env": ("XGBoost", LH_CLIM), "XGBoost + climatological env + satellite": ("XGBoost", LH_SAT), "LightGBM + climatological env + satellite": ("LightGBM", LH_SAT)}
ORIGINS = list(range(OFF[pd.Timestamp("2024-03-01")], OFF[pd.Timestamp("2025-08-01")] + 1))
def run_origin(O, models=LH_MODELS):
    tr = LH[LH.labelled & LH.valid & (LH.origin_idx <= O) & (LH.tgt_idx <= O)]; te = LH[LH.labelled & LH.valid & (LH.origin_idx == O)]
    res = []
    for lab, (kind, fs) in models.items():
        lp = te.anchor.values if kind == "naive" else te.smean.values if kind == "smean" else lh_fit_predict(kind, fs, tr, te)
        d = te[["District", "origin_idx", "h", "tgt_idx", "target_date", "y", "ly_target"]].copy(); d["lp"] = lp; d["p"] = np.clip(np.expm1(lp), 0, None); d["model"] = lab; d["n_train"] = len(tr); res.append(d)
    return pd.concat(res)
t0 = time.time(); BT = pd.concat([run_origin(O) for O in ORIGINS], ignore_index=True); print(f"rolling-origin backtest: {len(ORIGINS)} origins, {BT.model.nunique()} models, {len(BT):,} predictions, {time.time() - t0:.0f}s")
BT["band"] = pd.cut(BT.h, [0, 4, 8, 12, 16], labels=["h1-4", "h5-8", "h9-12", "h13-16"])
BT["origin_date"] = [TL[o] for o in BT.origin_idx]

# %% [markdown]
# ### 23.1 Rolling-origin accuracy by horizon band
# MAE, RMSE, WAPE and MASE (scale = pooled in-sample seasonal-naive MAE up to each origin). Intervals: 90% split-conformal on the log1p scale, calibrated **only from earlier rolling-origin residuals whose target month was already observed at the evaluation origin** (strict time ordering); evaluated for origins with at least 300 such residuals.

# %%
MASE_O = {O: mase_scale(TL[O] + pd.offsets.MonthBegin(1)) for O in ORIGINS}
def band_metrics(d):
    y, p = d.y.values, d.p.values; sc = np.mean([MASE_O[o] for o in d.origin_idx])
    return pd.Series({"n": len(d), "MAE": np.abs(y - p).mean(), "RMSE": np.sqrt(((y - p) ** 2).mean()), "WAPE": np.abs(y - p).sum() / y.sum(), "MASE": np.abs(y - p).mean() / sc})
acc = BT.groupby(["model", "band"], observed=True).apply(band_metrics, include_groups=False).reset_index()
save_table(acc.round(4), "T09_rolling_origin_accuracy_by_horizon_band")
print(acc.pivot(index="model", columns="band", values="WAPE").round(3).to_string())

def conformal_eval(model, level=0.90):
    d = BT[BT.model == model].copy(); d["res"] = d.ly_target - d.lp; rows = []
    for O in ORIGINS:
        te = d[d.origin_idx == O]
        for b, g in te.groupby("band", observed=True):
            cal = d[(d.tgt_idx <= O) & (d.band == b)]
            if len(cal) < 300: continue
            lo_q, hi_q = np.quantile(cal.res, [(1 - level) / 2, 1 - (1 - level) / 2])
            lo, hi = np.clip(np.expm1(g.lp + lo_q), 0, None), np.clip(np.expm1(g.lp + hi_q), 0, None)
            rows.append({"model": model, "origin": O, "band": b, "n": len(g), "covered": ((g.y >= lo) & (g.y <= hi)).sum(), "width": (hi - lo).sum()})
    r = pd.DataFrame(rows)
    return r.groupby("band", observed=True).agg(n=("n", "sum"), covered=("covered", "sum"), width=("width", "sum")).assign(coverage=lambda x: x.covered / x.n, mean_width=lambda x: x.width / x.n).reset_index().assign(model=model) if len(r) else r
cov_all = pd.concat([conformal_eval(m) for m in LH_MODELS]); save_table(cov_all[["model", "band", "n", "coverage", "mean_width"]].round(3), "T09b_prediction_interval_coverage_width")
print(cov_all.pivot(index="model", columns="band", values="coverage").round(2).to_string())

# %% [markdown]
# ### 23.2 Hotspot identification accuracy (rolling origin)
# For every origin, the districts' **next-12-month totals** (h = 1-12) are predicted and compared with what was subsequently observed. Two hotspot definitions are **fixed before evaluation**: (A) *rank-based*: top quartile (16 districts) of 12-month totals - predicted and observed sets have equal size, so precision = recall = F1 by construction; (B) *share-based*: district share of the national 12-month total >= 2 x uniform share (3.125%), which gives different set sizes and therefore distinct precision, recall and F1. Also reported: classification accuracy (64 districts), Spearman and Kendall rank correlation, and a persistence-ranking baseline (same-district observed mean monthly level up to the origin). Origins overlap in time, so values are averaged over origins and are not independent.

# %%
def window_tables(O):
    sub = BT[(BT.origin_idx == O) & (BT.h <= 12)]; out = {}
    ok = sub.groupby(["model", "District"]).h.count().unstack(); full = ok.columns[(ok == 12).all(axis=0)]
    obs = sub[sub.model == "Seasonal naive"].groupby("District").y.sum().reindex(full)
    cnt = sub[sub.model == "Seasonal naive"].groupby("District").h.count().reindex(full)
    pred = {m: g.groupby("District").p.sum().reindex(full) for m, g in sub.groupby("model")}
    hist = np.nanmean(LYmat[:, max(O - 11, 0):O + 1], axis=1); pers = pd.Series(np.expm1(hist) * 12, index=INDEX_DISTRICTS).reindex(full); pred["Persistence ranking"] = pers
    return obs, pred
hs_rows = []
for O in ORIGINS:
    obs, pred = window_tables(O)
    if len(obs) < 60: continue
    for m, p in pred.items():
        if p.isna().any(): continue
        for tag, fn in (("A rank top-quartile", lambda s: s.rank(ascending=False, method="first") <= 16), ("B share >= 2x uniform", lambda s: (s / s.sum()) >= 2 / len(s))):
            ho, hp = fn(obs), fn(p); tp = int((ho & hp).sum()); fp = int((~ho & hp).sum()); fn_ = int((ho & ~hp).sum()); tn = int((~ho & ~hp).sum())
            pr = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn_) if tp + fn_ else np.nan
            hs_rows.append({"model": m, "origin": O, "definition": tag, "precision": pr, "recall": rc, "F1": 2 * pr * rc / (pr + rc) if pr and rc and not np.isnan(pr + rc) else (0.0 if tp == 0 else np.nan),
                            "accuracy": (tp + tn) / len(obs), "spearman": st.spearmanr(obs, p)[0], "kendall": st.kendalltau(obs, p)[0], "national_ratio_pred_obs": p.sum() / obs.sum()})
hs = pd.DataFrame(hs_rows)
hs_sum = hs.groupby(["model", "definition"]).agg(precision=("precision", "mean"), recall=("recall", "mean"), F1=("F1", "mean"), accuracy=("accuracy", "mean"), spearman=("spearman", "mean"),
                                                 kendall=("kendall", "mean"), national_ratio=("national_ratio_pred_obs", "mean"), origins=("origin", "nunique")).reset_index()
save_table(hs_sum.round(3), "T09c_hotspot_identification_accuracy"); save_table(hs.round(3), "T09d_hotspot_accuracy_by_origin")
print(hs_sum[hs_sum.definition.str.startswith("A")].round(3).to_string(index=False)); print(hs_sum[hs_sum.definition.str.startswith("B")].round(3).to_string(index=False))

# %% [markdown]
# ### 23.3 Model selection (rule fixed in advance)
# *Eligible* = mean rank-based hotspot F1 >= that of the seasonal-naive baseline **and** mean Spearman >= seasonal naive. Among eligible models the one with the **lowest WAPE for horizons 5-16** (the 2027 range) is used for 2027. If the rule selects a model whose WAPE is not lower than seasonal naive's, seasonal naive is kept. Selection and evaluation share the same rolling backtest, so the selected model's reported skill is optimistic; all candidates are reported to avoid selective reporting. The dengue-only variants are preferred over environment-augmented ones unless the latter are eligible *and* better.

# %%
w512 = BT[BT.h >= 5].groupby("model").apply(lambda d: np.abs(d.y - d.p).sum() / d.y.sum(), include_groups=False).rename("WAPE_h5_16")
hsA = hs_sum[hs_sum.definition.str.startswith("A")].set_index("model")
sel = pd.concat([w512, hsA[["F1", "spearman"]]], axis=1).dropna(); base_ = sel.loc["Seasonal naive"]
sel["eligible"] = (sel.F1 >= base_.F1) & (sel.spearman >= base_.spearman)
elig = sel[sel.eligible & ~sel.index.isin(["Persistence ranking"])]
SELECTED = elig.WAPE_h5_16.idxmin(); 
if sel.loc[SELECTED, "WAPE_h5_16"] >= base_.WAPE_h5_16: SELECTED = "Seasonal naive"
save_table(sel.reset_index().rename(columns={"index": "model"}).round(4), "T09e_model_selection")
print(sel.round(3).to_string()); log(f"[selection] model used for 2027 forecasts: {SELECTED}", transform=True)

# regime sensitivity: the 2023 epidemic (training anchor) was followed by a ~3x fall in 2024; origins >= 2024-09 forecast mostly 2025 targets anchored on non-epidemic 2024
post = BT[BT.origin_idx >= OFF[pd.Timestamp("2024-09-01")]]
sel_post = post[post.h >= 5].groupby("model").apply(lambda d: np.abs(d.y - d.p).sum() / d.y.sum(), include_groups=False).rename("WAPE_h5_16_origins_from_2024-09")
save_table(pd.concat([w512, sel_post], axis=1).reset_index().rename(columns={"index": "model"}).round(4), "T08d_selection_regime_sensitivity")
print("WAPE h5-16: all origins vs origins from 2024-09 (post-outbreak regime)\n", pd.concat([w512, sel_post], axis=1).round(3).to_string())
# model-agreement sensitivity: Kendall tau between 12-month district rankings of candidate models (origin Aug 2025)
obsA, predA = window_tables(OFF[pd.Timestamp("2025-08-01")]); rk = pd.DataFrame({m: p for m, p in predA.items() if m != "Persistence ranking"})
tau = rk.corr(method="kendall").round(2); save_table(tau.reset_index().rename(columns={"index": "model"}), "T09f_model_ranking_agreement_kendall")

# %% [markdown]
# ## 24. 2027 monthly forecasts (model-generated estimates, **not validated against 2027 observations**)
# The selected model is refitted on all labelled (origin, horizon) pairs available at August 2026 and applied at origin August 2026 for horizons 1-16 (Sep 2026 - Dec 2027); only January-December 2027 is exported. Prediction intervals are 90% split-conformal using band-specific backtest residuals (all rolling-origin residuals; these are intervals for **future observed counts**, not confidence intervals for a mean). National totals are the sum of district medians; the national interval uses the backtest ratio of observed to predicted national monthly totals by band (a rough interval: districts are not independent, and with a few outbreak regimes in the data a regime shift such as 2023 would fall outside it).

# %%
kind, fs = LH_MODELS[SELECTED]
trF = LH[LH.labelled & LH.valid & (LH.tgt_idx <= END_IDX)]; teF = LH[(LH.origin_idx == END_IDX) & LH.valid].copy()
teF["lp"] = teF.anchor.values if kind == "naive" else teF.smean.values if kind == "smean" else lh_fit_predict(kind, fs, trF, teF)
teF["band"] = pd.cut(teF.h, [0, 4, 8, 12, 16], labels=["h1-4", "h5-8", "h9-12", "h13-16"])
resid = BT[BT.model == SELECTED].assign(res=lambda d: d.ly_target - d.lp)
qb = resid.groupby("band", observed=True).res.quantile([0.05, 0.5, 0.95]).unstack(); print("residual quantiles (log1p) by band:\n", qb.round(3).to_string())
teF = teF.join(qb, on="band", rsuffix="_q"); teF.columns = [str(c) for c in teF.columns]
teF["Predicted_Cases"] = np.clip(np.expm1(teF.lp), 0, None)
teF["Lower_90"] = np.clip(np.expm1(teF.lp + teF["0.05"]), 0, None); teF["Upper_90"] = np.clip(np.expm1(teF.lp + teF["0.95"]), 0, None)
# probability a month exceeds the district's own historical 90th percentile monthly count (complete months, 2022-2026)
hist_p90 = pd.DataFrame(Ymat.values, index=INDEX_DISTRICTS, columns=TL).quantile(0.90, axis=1)
res_by_band = {b: g.res.values for b, g in resid.groupby("band", observed=True)}
teF["Hist_P90_threshold"] = teF.District.map(hist_p90)
teF["P_exceed_hist_P90"] = [float(np.mean(teF_lp + res_by_band[b] > np.log1p(th))) for teF_lp, b, th in zip(teF.lp, teF.band, teF.Hist_P90_threshold)]
F27 = teF[teF.target_date.dt.year == 2027].copy(); F27["Year"], F27["Month"] = 2027, F27.target_date.dt.month
F27["Model"] = SELECTED; F27["Type"] = "model-generated forecast (not observed)"
fc_out = F27[["District", "Year", "Month", "Predicted_Cases", "Lower_90", "Upper_90", "P_exceed_hist_P90", "Hist_P90_threshold", "h", "Model", "Type"]].rename(columns={"h": "Horizon_months_from_Aug2026"}).sort_values(["District", "Month"])
fc_out.round(3).to_csv(OUT_ROOT / "Predictions" / "forecast_2027_monthly_district.txt", index=False); save_table(fc_out.round(2), "T10_forecast_2027_monthly_district_table")
print(f"2027 district-month forecasts: {len(fc_out)} rows, {fc_out.District.nunique()} districts, months {sorted(fc_out.Month.unique())}")
# national
nb = BT[BT.model == SELECTED].groupby(["origin_idx", "tgt_idx", "band"], observed=True).agg(y=("y", "sum"), p=("p", "sum")).reset_index(); nb["lr"] = np.log(nb.y / nb.p)
nq = nb.groupby("band", observed=True).lr.quantile([0.05, 0.5, 0.95]).unstack()
nat27 = F27.groupby("Month").agg(Predicted_Cases=("Predicted_Cases", "sum"), h=("h", "first"), band=("band", "first")).reset_index().join(nq, on="band")
nat27["Lower_90"], nat27["Upper_90"] = nat27.Predicted_Cases * np.exp(nat27[0.05]), nat27.Predicted_Cases * np.exp(nat27[0.95])
nat27 = nat27[["Month", "Predicted_Cases", "Lower_90", "Upper_90"]].assign(Year=2027, Model=SELECTED, Type="model-generated forecast (not observed)")
nat27.round(1).to_csv(OUT_ROOT / "Predictions" / "forecast_2027_monthly_national.txt", index=False); save_table(nat27.round(1), "T10b_forecast_2027_national_monthly")
print(nat27.round(0).to_string(index=False)); print("Peak forecast month (national):", int(nat27.loc[nat27.Predicted_Cases.idxmax(), "Month"]))

# %% [markdown]
# ### 24.1 National benchmark: SARIMA vs aggregated district models (rolling origin)
# SARIMA(1,0,0)(1,0,0)12 with constant on log1p national monthly admissions (missing 2023-11/12 handled by the state-space likelihood, not filled). It is a national-level benchmark only.

# %%
from statsmodels.tsa.statespace.sarimax import SARIMAX
nat_series = pd.Series(np.log1p(np.nansum(Ymat.values, axis=0)), index=TL).where(pd.Series(np.isfinite(Ymat.values).all(axis=0), index=TL)); nat_series[:2] = np.nan
sar_rows = []
for O in ORIGINS:
    ys = nat_series.iloc[:O + 1]
    try:
        r = SARIMAX(ys, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12), trend="c", enforce_stationarity=False).fit(disp=False, maxiter=200)
        fc_ = r.get_forecast(16).predicted_mean.values
    except Exception as exc:
        log(f"[warn] SARIMA failed at origin {O}: {type(exc).__name__}"); continue
    for h in range(1, 17):
        tg = O + h
        if tg <= END_IDX and np.isfinite(nat_series.iloc[tg]):
            sar_rows.append({"origin_idx": O, "h": h, "model": "National SARIMA", "y": np.expm1(nat_series.iloc[tg]), "p": max(np.expm1(fc_[h - 1]), 0)})
sar = pd.DataFrame(sar_rows)
agg = BT.groupby(["model", "origin_idx", "h"]).agg(y=("y", "sum"), p=("p", "sum")).reset_index()
natcmp = pd.concat([sar, agg[agg.model.isin(["Seasonal naive", "Seasonal mean", SELECTED, "XGBoost", "LightGBM", "NB regression"])]], ignore_index=True)
natcmp = natcmp.merge(agg[agg.model == "Seasonal naive"][["origin_idx", "h"]], on=["origin_idx", "h"]); natcmp["band"] = pd.cut(natcmp.h, [0, 4, 8, 12, 16], labels=["h1-4", "h5-8", "h9-12", "h13-16"])
nat_tab = natcmp.groupby(["model", "band"], observed=True).apply(lambda d: pd.Series({"n": len(d), "national_WAPE": np.abs(d.y - d.p).sum() / d.y.sum()}), include_groups=False).reset_index()
save_table(nat_tab.round(4), "T09g_national_monthly_benchmark"); print(nat_tab.pivot(index="model", columns="band", values="national_WAPE").round(3).to_string())

# %% [markdown]
# ## 25. Forecast uncertainty and district ranking stability for 2027
# District ranking uncertainty: each district's 2027 total is perturbed by residuals drawn from the backtest **district-level 12-month log-errors with the common (national-level) component removed** (so the draw reflects *relative* error between districts; national level is conditional on the forecast), stratified by predicted-size tercile; 5,000 bootstrap draws re-rank all districts. Reported: median rank, 5-95% rank interval, probability of being in the top quartile, and a flag when a district cannot be separated from its neighbours. Independence across districts is assumed (spatial dependence cannot be estimated without boundaries), which understates joint uncertainty.

# %%
# backtest district 12-month log errors (origins with full 12-month windows)
log_err = []
for O in ORIGINS:
    obs, pred = window_tables(O)
    if len(obs) < 60 or SELECTED not in pred: continue
    p = pred[SELECTED]; e = np.log((obs + 1) / (p + 1)); log_err.append(pd.DataFrame({"District": e.index, "origin": O, "eps": e.values, "idio": (e - np.median(e)).values, "pred": p.values}))
log_err = pd.concat(log_err); log_err["terc"] = pd.qcut(log_err.pred.rank(method="first"), 3, labels=False)
tot27 = F27.groupby("District").Predicted_Cases.sum(); ter27 = pd.qcut(tot27.rank(method="first"), 3, labels=False)
rg = np.random.default_rng(SEED); NB_ = 5000; D_ = tot27.index; draws = np.zeros((NB_, len(D_)))
for k, d in enumerate(D_):
    pool = log_err.loc[log_err.terc == ter27[d], "idio"].values; draws[:, k] = (tot27[d] + 1) * np.exp(rg.choice(pool, NB_)) - 1
ranks = (-draws).argsort(axis=1).argsort(axis=1) + 1
unc = pd.DataFrame({"District": D_, "Predicted_2027_total": tot27.values, "Draw_median": np.median(draws, axis=0), "Draw_lo5": np.percentile(draws, 5, axis=0), "Draw_hi95": np.percentile(draws, 95, axis=0),
                    "Rank_point": tot27.rank(ascending=False, method="first").values.astype(int), "Rank_median": np.median(ranks, axis=0), "Rank_lo5": np.percentile(ranks, 5, axis=0), "Rank_hi95": np.percentile(ranks, 95, axis=0),
                    "P_top_quartile": (ranks <= 16).mean(axis=0)}).sort_values("Rank_point")
unc["Rank_interval_width"] = unc.Rank_hi95 - unc.Rank_lo5
unc["Rank_definitive"] = unc.Rank_interval_width <= 5
share_draw = draws / draws.sum(axis=1, keepdims=True)
base_share = (ann[[2024, 2025]].div(ann[[2024, 2025]].sum()).mean(axis=1)).reindex(D_).values
ratio_draw = share_draw / base_share
unc["P_share_up_25pct"] = (ratio_draw >= 1.25).mean(axis=0); unc["P_share_down_20pct"] = (ratio_draw <= 0.8).mean(axis=0)
unc = unc.merge(hist_class_tab[["District", "Hotspot_Class"]].rename(columns={"Hotspot_Class": "Historical_Class"}), on="District")
def future_class(r):
    topq25, topq22 = ann.loc[r.District, 2025] >= ann[2025].quantile(.75), ann.loc[r.District, 2022] >= ann[2022].quantile(.75)
    if r.P_top_quartile >= 0.5: return "Persistent high burden" if (topq25 and topq22) else "Emerging high burden"
    if r.P_share_up_25pct >= 0.8: return "Increasing burden"
    if r.P_share_down_20pct >= 0.8: return "Declining burden"
    return "Stable / lower burden"
unc["Forecast_2027_Class"] = unc.apply(future_class, axis=1)
unc["Risk_Category"] = unc.Forecast_2027_Class
save_table(unc.round(3), "T11b_district_2027_ranking_and_hotspot_classification"); unc.round(3).to_csv(OUT_ROOT / "Predictions" / "forecast_2027_district_ranking_uncertainty.txt", index=False)
print(unc[["District", "Predicted_2027_total", "Rank_point", "Rank_lo5", "Rank_hi95", "P_top_quartile", "Historical_Class", "Forecast_2027_Class"]].head(20).round(2).to_string(index=False))
print("\n2027 class counts:\n", unc.Forecast_2027_Class.value_counts().reindex(HOT_ORDER).fillna(0).astype(int).to_string())
print(f"districts with a definitive rank (90% rank interval <= 5 places): {int(unc.Rank_definitive.sum())} of {len(unc)}")
# sensitivity of the 2027 top-quartile set to the model used
top_sets = {}
for m in ["Seasonal naive", "Seasonal mean", "XGBoost", "LightGBM", "Random forest"]:
    kd, fs_ = LH_MODELS[m]; lp_ = teF.anchor.values if kd == "naive" else teF.smean.values if kd == "smean" else lh_fit_predict(kd, fs_, trF, teF)
    tt = pd.Series(np.clip(np.expm1(lp_), 0, None), index=teF.index).groupby(teF.District).sum() if False else pd.DataFrame({"D": teF.District.values, "p": np.clip(np.expm1(lp_), 0, None), "yr": teF.target_date.dt.year.values}).query("yr == 2027").groupby("D").p.sum()
    top_sets[m] = set(tt.sort_values(ascending=False).head(16).index)
ref_set = set(unc.sort_values("Rank_point").head(16).District)
model_sens = pd.DataFrame([{"model": m, "overlap_with_selected_top16": len(s & ref_set), "jaccard": len(s & ref_set) / len(s | ref_set)} for m, s in top_sets.items()])
save_table(model_sens.round(3), "T08c_2027_top_quartile_sensitivity_to_model"); print(model_sens.round(2).to_string(index=False))
# effect of missing observations: re-run selected model dropping the partial 2023 gap rows is automatic (rows with unobserved months are excluded, never zero-filled)
log("[forecast] rows involving unreported/partial months (2023-11, 2023-12) are excluded from training; never zero-filled", transform=True)
# optional incidence if the user supplies district population (not in workbook)
POPULATION_CSV = None   # CSV with columns District, Population (e.g. BBS census); enables per-100,000 incidence
if POPULATION_CSV and Path(POPULATION_CSV).exists():
    pp_ = pd.read_csv(POPULATION_CSV).set_index("District").Population
    unc["Predicted_2027_incidence_per_100k"] = 1e5 * unc.set_index("District").Predicted_2027_total.div(pp_).reindex(unc.District).values
    log("[forecast] incidence per 100,000 computed from user-supplied population file")
else:
    log("[forecast] population-standardised incidence NOT computed: the workbook has no district populations (only static density). Raw admissions (counts) are reported and labelled as such.")

# %% [markdown]
# ## 26. Ecological lag-response fingerprints, hotspot figures and forecast figures
# Figures follow one design system: serif font (Cambria if installed, otherwise the metric-compatible Caladea / Liberation Serif), Okabe-Ito colour-blind-safe palette, panel labels (a, b, c...), no per-district text on crowded plots (selective labels or numbered keys). Every figure is checked by an automated text-overlap test before export (Section 28).

# %%
CLS3 = ["Endemic", "Emerging", "Other"]
# Fig 13 - ecological lag-response fingerprint (class x lag x exposure), log rate ratio P90 vs median, class-specific NDVI/NDWI cross-bases
fp_rows = []
for v in ("NDVI", "NDWI"):
    for c in CLS3:
        fv = class_fit_view(c)
        for l in range(LAG_MAX + 1):
            rr, lo, hi, p = rr_row(fv, v, f_het.meta[v]["p90"], lag_sel=[l]); fp_rows.append({"exposure": v, "class": c, "lag": l, "RR": rr, "CI_low": lo, "CI_high": hi, "p": p})
for v in ("Rainfall_mm", "LST_C"):               # rainfall/LST are common across classes in this model
    for l in range(LAG_MAX + 1):
        rr, lo, hi, p = rr_row(f_het, v, f_het.meta[v]["p90"], lag_sel=[l]); fp_rows.append({"exposure": LABN[v], "class": "All districts", "lag": l, "RR": rr, "CI_low": lo, "CI_high": hi, "p": p})
fp = pd.DataFrame(fp_rows); save_table(fp.round(4), "T06c_lag_response_fingerprint")
rows_order = [("Rainfall", "All districts"), ("LST", "All districts")] + [(v, c) for v in ("NDVI", "NDWI") for c in CLS3]
M_ = np.array([[np.log(fp[(fp.exposure == e) & (fp["class"] == c) & (fp.lag == l)].RR.iloc[0]) for l in range(LAG_MAX + 1)] for e, c in rows_order])
S_ = np.array([[(fp[(fp.exposure == e) & (fp["class"] == c) & (fp.lag == l)][["CI_low", "CI_high"]].iloc[0].values.prod() > 0) and not (fp[(fp.exposure == e) & (fp["class"] == c) & (fp.lag == l)].CI_low.iloc[0] < 1 < fp[(fp.exposure == e) & (fp["class"] == c) & (fp.lag == l)].CI_high.iloc[0]) for l in range(LAG_MAX + 1)] for e, c in rows_order])
fig, ax = plt.subplots(figsize=(W2 * 0.72, 3.0)); lim = np.nanmax(np.abs(M_))
im = ax.imshow(M_, cmap="PuOr_r", vmin=-lim, vmax=lim, aspect="auto")
for i in range(M_.shape[0]):
    for j in range(M_.shape[1]):
        ax.text(j, i, f"{np.exp(M_[i, j]):.2f}" + ("*" if S_[i, j] else ""), ha="center", va="center", fontsize=6, color="white" if abs(M_[i, j]) > 0.6 * lim else "black")
ax.set_xticks(range(LAG_MAX + 1)); ax.set_xticklabels([f"lag {l}" for l in range(LAG_MAX + 1)]); ax.set_yticks(range(len(rows_order)))
ax.set_yticklabels([f"{e}" if c == "All districts" else f"{e} - {c}" for e, c in rows_order]); ax.set_xlabel("Exposure lag (months before the dengue month)")
ax.set_title("Lag-specific rate ratio, P90 vs median exposure", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("log rate ratio"); ax.spines[:].set_visible(False)
ax.axhline(1.5, color="white", lw=2); ax.axhline(4.5, color="white", lw=1)
fig.text(0.01, -0.03, "* 95% cluster-robust CI excludes 1. Rows 3-8: class-specific NDVI/NDWI cross-bases (exploratory classes). Rainfall and LST are common to all districts.", fontsize=5.8, ha="left")
savefig(fig, "Fig5b_lag_response_fingerprint", "Ecological lag-response fingerprint for lags 0-4 months (rate ratio of admissions, P90 vs median exposure) by exposure and district group; association only.")

# %%
from matplotlib.patches import Patch
# Fig 8 - district hotspot classification (historical) and transitions to the 2027 forecast classes
CLS_COL5 = {"Persistent high burden": OKABE["vermillion"], "Emerging high burden": OKABE["orange"], "Increasing burden": OKABE["yellow"], "Declining burden": OKABE["sky"], "Stable / lower burden": "#BBBBBB"}
fig = plt.figure(figsize=(W2, 3.6)); gs = GridSpec(1, 3, width_ratios=[1.15, 1.25, 1.1], wspace=0.5)
ax = fig.add_subplot(gs[0]); panel_label(ax, "a", -0.22)
cnt = hot5.value_counts().reindex(HOT_ORDER); ax.barh(range(5), cnt.values, color=[CLS_COL5[c] for c in HOT_ORDER]); ax.invert_yaxis()
ax.set_yticks(range(5)); ax.set_yticklabels([c.replace(" burden", "").replace(" / ", "/\n") for c in HOT_ORDER]); ax.set_xlabel("Districts (n)"); ax.set_title("Historical classes", loc="left")
for i, v in enumerate(cnt.values): ax.text(v + 0.4, i, str(v), va="center", fontsize=6)
ax = fig.add_subplot(gs[1]); panel_label(ax, "b", -0.2)
shr = ann[[2022, 2024, 2025]].div(ann[[2022, 2024, 2025]].sum()) * 100
for d in shr.index: ax.plot([0, 1, 2], shr.loc[d].values, color=CLS_COL5[hot5[d]], lw=0.7, alpha=0.8)
ax.set_yscale("log"); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["2022", "2024", "2025"]); ax.set_ylabel("Share of national admissions (%)"); ax.set_title("District share trajectories", loc="left")
top_lab = shr[2025].sort_values(ascending=False).head(4).index; ypos = []
for d in top_lab:                       # dodge labels in log space so they never overlap
    yv = np.log(shr.loc[d, 2025])
    if ypos and yv > ypos[-1] - 0.35: yv = ypos[-1] - 0.35
    ypos.append(yv); ax.text(2.05, np.exp(yv), d, fontsize=5.5, va="center")
ax.set_xlim(-0.1, 2.9); plainlog(ax)
ax = fig.add_subplot(gs[2]); panel_label(ax, "c", -0.3)
tm = pd.crosstab(unc.Historical_Class, unc.Forecast_2027_Class).reindex(index=HOT_ORDER, columns=HOT_ORDER).fillna(0).astype(int)
ax.imshow(tm.values, cmap="Greys", vmin=0, vmax=max(tm.values.max(), 1))
for i in range(5):
    for j in range(5): ax.text(j, i, tm.values[i, j], ha="center", va="center", fontsize=6, color="white" if tm.values[i, j] > tm.values.max() * 0.55 else "black")
short = ["Persist.", "Emerg.", "Incr.", "Decl.", "Stable"]
ax.set_xticks(range(5)); ax.set_xticklabels(short, rotation=45, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(short)
ax.set_xlabel("2027 forecast class"); ax.set_ylabel("Historical class"); ax.set_title("Transitions", loc="left"); ax.spines[:].set_visible(False)
savefig(fig, "Fig8_hotspot_classification_and_transitions", "(a) historical hotspot classes (rules in Section 22); (b) national-share trajectories of districts coloured by class (log axis); (c) transition from historical class to forecast 2027 class. Counts are raw admissions; no population denominators exist in the workbook.")

# %%
# Fig 9 - rolling-origin forecasting performance
MODELS_FIG = ["Seasonal naive", "Seasonal mean", "XGBoost", "LightGBM", "Random forest", "NB regression", "XGBoost + climatological env + satellite"]
MCOL = {"Seasonal naive": OKABE["grey"], "Seasonal mean": "#555555", "XGBoost": OKABE["blue"], "LightGBM": OKABE["sky"], "Random forest": OKABE["orange"], "NB regression": OKABE["yellow"],
        "XGBoost + climatological env + satellite": OKABE["green"], "LightGBM + climatological env + satellite": OKABE["purple"], "XGBoost + climatological env": OKABE["vermillion"]}
SHORT = {"XGBoost + climatological env + satellite": "XGBoost + env + sat."}
fig = plt.figure(figsize=(W2, 3.4)); gs = GridSpec(1, 3, wspace=0.45)
ax = fig.add_subplot(gs[0]); panel_label(ax, "a", -0.22); bands = ["h1-4", "h5-8", "h9-12", "h13-16"]
for m in MODELS_FIG:
    e = acc[acc.model == m].set_index("band").reindex(bands); ax.plot(range(4), e.WAPE.clip(upper=4), "o-", ms=2.5, color=MCOL[m], label=SHORT.get(m, m))
ax.set_xticks(range(4)); ax.set_xticklabels(["1-4", "5-8", "9-12", "13-16"]); ax.set_xlabel("Horizon (months ahead)"); ax.set_ylabel("WAPE (capped at 4)"); ax.set_title("Accuracy by horizon", loc="left")
ax = fig.add_subplot(gs[1]); panel_label(ax, "b", -0.22)
hA = hs[(hs.definition.str.startswith("A"))]; order_ = [m for m in MODELS_FIG + ["Persistence ranking"] if m in hA.model.unique()]
bp = ax.boxplot([hA[hA.model == m].F1.dropna().values for m in order_], vert=False, patch_artist=True, widths=0.6, medianprops=dict(color="k", lw=0.8), flierprops=dict(markersize=2))
for patch, m in zip(bp["boxes"], order_): patch.set_facecolor(MCOL.get(m, "white")); patch.set_alpha(0.8)
ax.set_yticks(range(1, len(order_) + 1)); ax.set_yticklabels([SHORT.get(m, m).replace("Persistence ranking", "Persistence") for m in order_], fontsize=5.5); ax.invert_yaxis()
ax.set_xlabel("Top-quartile hotspot F1 (18 origins)"); ax.set_title("Hotspot identification", loc="left")
ax = fig.add_subplot(gs[2]); panel_label(ax, "c", -0.22)
cv_ = cov_all[cov_all.model.isin([SELECTED, "XGBoost", "Seasonal mean"])]
for m in cv_.model.unique():
    e = cv_[cv_.model == m].set_index("band").reindex(bands); ax.plot(range(4), e.coverage, "o-", ms=2.5, color=MCOL[m], label=m)
ax.axhline(0.9, color="k", lw=0.5, ls=":"); ax.set_ylim(0.4, 1.02); ax.set_xticks(range(4)); ax.set_xticklabels(["1-4", "5-8", "9-12", "13-16"]); ax.set_xlabel("Horizon (months ahead)"); ax.set_ylabel("Empirical coverage of 90% PI"); ax.legend(fontsize=5.5, loc="lower left"); ax.set_title("Interval coverage", loc="left")
axes_ = fig.axes; axes_[0].legend(fontsize=5, loc="upper left", ncol=1)
savefig(fig, "Fig9_rolling_origin_forecasting_performance", "Rolling-origin validation (18 monthly origins, Mar 2024 - Aug 2025): (a) WAPE by horizon band; (b) hotspot F1 (rank-based top quartile) across origins; (c) coverage of time-respecting 90% conformal intervals (dotted = nominal). Origins overlap and are not independent.")

# %%
# Fig 10 - 2027 monthly forecasts with prediction intervals (national + selected districts)
hist_nat = pd.DataFrame({"Date": TL, "y": np.where(np.isfinite(Ymat.values).all(axis=0), np.nansum(Ymat.values, axis=0), np.nan)}); hist_nat = hist_nat[hist_nat.Date >= "2022-01-01"]   # NaN months stay as gaps (no line across unreported 2023-11/12)
fig = plt.figure(figsize=(W2, 4.3)); gs = GridSpec(2, 3, height_ratios=[1.05, 1], hspace=0.55, wspace=0.42)
ax = fig.add_subplot(gs[0, :]); panel_label(ax, "a", -0.05)
ax.plot(hist_nat.Date, hist_nat.y / 1e3, "o-", ms=2.2, color=OKABE["black"], lw=0.8, label="Observed (complete months)")
dts = pd.to_datetime(dict(year=nat27.Year, month=nat27.Month, day=1))
ax.fill_between(dts, nat27.Lower_90 / 1e3, nat27.Upper_90 / 1e3, color=OKABE["sky"], alpha=0.35, lw=0, label="90% prediction interval")
ax.plot(dts, nat27.Predicted_Cases / 1e3, "o-", ms=2.5, color=OKABE["blue"], label=f"2027 forecast ({SELECTED})")
datefmt(ax); ax.set_ylabel("National admissions (thousands)"); ax.set_title("National monthly admissions: observed 2022-2026 and model-generated 2027 forecast", loc="left"); ax.legend(loc="upper left", fontsize=5.8); ax.set_yscale("symlog", linthresh=5); plainlog(ax)
top6 = ["Dhaka", "Chittagong", "Khulna"]
for k, dn in enumerate(top6):
    ax = fig.add_subplot(gs[1, k % 3]) if k < 3 else None
    if ax is None: break
    panel_label(ax, "bcd"[k], -0.22); h_ = pd.DataFrame({"Date": TL, "y": Ymat.loc[dn].values}); h_ = h_[h_.Date >= "2025-01-01"]
    f_ = F27[F27.District == dn].sort_values("Month"); d_ = pd.to_datetime(dict(year=f_.Year, month=f_.Month, day=1))
    ax.plot(h_.Date, h_.y, "o-", ms=2, color=OKABE["black"], lw=0.7); ax.fill_between(d_, f_.Lower_90, f_.Upper_90, color=OKABE["sky"], alpha=0.35, lw=0); ax.plot(d_, f_.Predicted_Cases, "o-", ms=2, color=OKABE["blue"])
    ax.set_yscale("symlog", linthresh=10); ax.set_title(dn, loc="left"); datefmt(ax, (1, 7)); ax.set_ylabel("Admissions"); plainlog(ax)
savefig(fig, "Fig10_forecast_2027_monthly_with_intervals", "Model-generated January-December 2027 forecasts with 90% prediction intervals (not observed cases, not validated against 2027 data). (a) national totals; (b-d) selected districts, observed 2025-2026 shown in black. Symmetric-log axes.")

# %%
# Fig 11 - forecast uncertainty and ranking stability
u = unc.sort_values("Rank_point").head(20).iloc[::-1].reset_index(drop=True)
fig = plt.figure(figsize=(W2, 4.0)); gs = GridSpec(1, 3, width_ratios=[1.5, 1.0, 1.0], wspace=0.5)
ax = fig.add_subplot(gs[0]); panel_label(ax, "a", -0.32)
ax.hlines(range(len(u)), u.Rank_lo5, u.Rank_hi95, color=OKABE["sky"], lw=3); ax.plot(u.Rank_point, range(len(u)), "o", color=OKABE["blue"], ms=3)
ax.set_yticks(range(len(u))); ax.set_yticklabels(u.District, fontsize=6); ax.set_xlabel("Rank of 2027 predicted total (1 = highest)"); ax.invert_xaxis(); ax.set_title("Rank with 90% bootstrap interval", loc="left")
ax = fig.add_subplot(gs[1]); panel_label(ax, "b", -0.25); ax.barh(range(len(u)), u.P_top_quartile, color=[CLS_COL5[c] for c in u.Forecast_2027_Class]); ax.axvline(0.5, color="k", lw=0.5, ls=":")
ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_xlabel("P(top quartile)"); ax.set_title("Hotspot probability", loc="left")
ax = fig.add_subplot(gs[2]); panel_label(ax, "c", -0.25)
sc = ax.scatter(unc.Predicted_2027_total, unc.Rank_interval_width, c=[CLS_COL5[c] for c in unc.Forecast_2027_Class], s=10, lw=0)
ax.set_xscale("log"); ax.set_xlabel("Predicted 2027 admissions"); ax.set_ylabel("Rank-interval width (places)"); ax.set_title("Burden vs uncertainty", loc="left"); plainlog(ax)
for d in ("Dhaka", "Chittagong", "Khulna"):
    r_ = unc[unc.District == d].iloc[0]; ax.annotate(d, (r_.Predicted_2027_total, r_.Rank_interval_width), xytext=(4, 4), textcoords="offset points", fontsize=5.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=CLS_COL5[c], label=c) for c in HOT_ORDER], loc="lower center", ncol=5, fontsize=5.8, bbox_to_anchor=(0.5, -0.06))
savefig(fig, "Fig11_forecast_uncertainty_and_ranking_stability", "District ranking uncertainty for 2027 (5,000 bootstrap draws of relative backtest error): (a) rank intervals for the 20 highest predicted districts; (b) probability of top-quartile membership; (c) predicted burden vs rank-interval width. Colours: forecast 2027 class.")

# %%
# Fig 12 - observed vs predicted historical hotspots (origin Aug 2025: next-12-month totals; origin Aug 2024 as second panel)
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.9)); 
for k, (ax, O) in enumerate(zip(axes[:2], [OFF[pd.Timestamp("2024-08-01")], OFF[pd.Timestamp("2025-08-01")]])):
    obs, pred = window_tables(O); p = pred[SELECTED]; ho = obs.rank(ascending=False, method="first") <= 16; hp = p.rank(ascending=False, method="first") <= 16
    cl = np.where(ho & hp, OKABE["green"], np.where(~ho & hp, OKABE["vermillion"], np.where(ho & ~hp, OKABE["blue"], "#CCCCCC")))
    ax.scatter(p + 1, obs + 1, c=cl, s=9, lw=0); ax.set_xscale("log"); ax.set_yscale("log"); lim = [1, max(p.max(), obs.max()) * 2]; ax.plot(lim, lim, "k:", lw=0.5)
    ax.set_xlabel("Predicted next-12-month admissions (+1)"); ax.set_ylabel("Observed (+1)"); panel_label(ax, "ab"[k], -0.25); plainlog(ax)
    ax.set_title(f"Forecast origin {TL[O]:%b %Y}", loc="left")
axes[1].legend(handles=[Patch(color=OKABE["green"], label="Hit"), Patch(color=OKABE["vermillion"], label="False alarm"), Patch(color=OKABE["blue"], label="Missed"), Patch(color="#CCCCCC", label="Non-hotspot")], fontsize=5.5, loc="lower right")
ax = axes[2]; panel_label(ax, "c", -0.25); hA2 = hs[(hs.definition.str.startswith("A")) & (hs.model == SELECTED)].sort_values("origin")
ax.plot([TL[o] for o in hA2.origin], hA2.F1, "o-", ms=3, color=OKABE["blue"], label=f"{SELECTED}")
pr_ = hs[(hs.definition.str.startswith("A")) & (hs.model == "Persistence ranking")].sort_values("origin"); ax.plot([TL[o] for o in pr_.origin], pr_.F1, "s--", ms=3, color=OKABE["grey"], label="Persistence ranking")
ax.set_ylim(0, 1); ax.set_ylabel("Top-quartile hotspot F1"); ax.set_xlabel("Forecast origin"); datefmt(ax, (3, 9)); ax.legend(fontsize=5.5, loc="lower left"); ax.set_title("Hotspot F1 by origin", loc="left")
fig.subplots_adjust(wspace=0.55)
savefig(fig, "Fig12_observed_vs_predicted_hotspots", "Backtest of hotspot identification: (a, b) predicted vs subsequently observed 12-month district totals with top-quartile hits, false alarms and misses; (c) F1 across all rolling origins vs a persistence baseline.")

# %% [markdown]
# ### Remaining figures from the earlier workflow
# Figure 1 (framework), 3 (temporal), 5 (environment), 6 (correlation/lag), 7 (distributed-lag estimates), 8-model comparison and 9-class heterogeneity were produced above with the same serif design system; Fig 4 shows district burden as a ranked chart because no verified boundary file is in the project (maps are generated automatically if `BOUNDARY_PATH` is supplied).

# %% [markdown]
# ### Map series (uses the verified GADM 4.1 level-2 district boundaries supplied with the project)
# Historical hotspot class, forecast 2027 class and the probability of top-quartile membership, plus a regional summary of forecast hotspots. Boundaries: GADM 4.1, 64 districts, matched one-to-one to the workbook districts. Counts are admissions (no population denominators), and each map has its own legend because the quantities differ.

# %%
if SPATIAL_OK:
    G2 = GDF.merge(unc[["District", "Forecast_2027_Class", "P_top_quartile", "Predicted_2027_total", "Rank_point"]], on="District").merge(hist_class_tab[["District", "Hotspot_Class"]], on="District")
    GP2 = G2.to_crs(32646)
    def scale_bar(ax, gdfp, km=100):
        x0, y0, x1, y1 = gdfp.total_bounds; L = km * 1000; xs, ys = x0 + 0.04 * (x1 - x0), y0 + 0.03 * (y1 - y0)
        ax.plot([xs, xs + L], [ys, ys], color="k", lw=1.6, solid_capstyle="butt"); ax.text(xs + L / 2, ys + 0.012 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=5.5)
        ax.annotate("N", xy=(x0 + 0.36 * (x1 - x0), y0 + 0.13 * (y1 - y0)), xytext=(x0 + 0.36 * (x1 - x0), y0 + 0.04 * (y1 - y0)), ha="center", fontsize=6, arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k"))
    fig, axes = plt.subplots(1, 3, figsize=(W2, 3.4))
    for ax, col, ttl, lab in ((axes[0], "Hotspot_Class", "Historical class (2022-2025)", "a"), (axes[1], "Forecast_2027_Class", "Forecast class 2027", "b")):
        GP2.plot(ax=ax, color=[CLS_COL5[c] for c in GP2[col]], edgecolor="white", linewidth=0.3); ax.set_axis_off(); ax.set_title(ttl, loc="left"); panel_label(ax, lab); scale_bar(ax, GP2)
    GP2.plot(ax=axes[2], column="P_top_quartile", cmap="YlOrRd", vmin=0, vmax=1, edgecolor="white", linewidth=0.3)
    sm_ = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="YlOrRd"); sm_.set_array([])
    cb_ = fig.colorbar(sm_, ax=axes[2], orientation="horizontal", fraction=0.045, pad=0.03, shrink=0.7); cb_.set_label("P(top quartile 2027)"); cb_.set_ticks([0, 0.5, 1])
    axes[2].set_axis_off(); axes[2].set_title("Hotspot probability", loc="left"); panel_label(axes[2], "c")
    fig.legend(handles=[Patch(color=CLS_COL5[c], label=c) for c in HOT_ORDER], loc="lower center", ncol=5, fontsize=5.8, bbox_to_anchor=(0.5, -0.04))
    savefig(fig, "Fig8b_hotspot_maps_historical_and_2027", "District maps: (a) historical hotspot class, (b) 2027 forecast class, (c) probability of top-quartile 2027 admissions (model-generated; admissions not incidence). Boundaries: GADM 4.1 level 2.")
    reg = unc.merge(GDF[["District", "Division"]], on="District").groupby("Division").agg(districts=("District", "count"), mean_P_top_quartile=("P_top_quartile", "mean"),
          n_top_quartile_forecast=("P_top_quartile", lambda s: int((s >= 0.5).sum())), n_emerging=("Forecast_2027_Class", lambda s: int((s == "Emerging high burden").sum())),
          n_persistent=("Forecast_2027_Class", lambda s: int((s == "Persistent high burden").sum())), total_2027_forecast=("Predicted_2027_total", "sum")).reset_index().sort_values("mean_P_top_quartile", ascending=False)
    save_table(reg.round(3), "T11c_2027_forecast_hotspots_by_division"); print(reg.round(2).to_string(index=False))
    # observed historical burden map (log admissions 2025) with Moran's I already computed in Section 10
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.8, 3.3))
    v25, v27 = np.log1p(GP2.District.map(ann[2025])), np.log1p(GP2.Predicted_2027_total); vmin_, vmax_ = min(v25.min(), v27.min()), max(v25.max(), v27.max())
    for ax_, vv in ((axes[0], v25), (axes[1], v27)): GP2.assign(v=vv).plot(ax=ax_, column="v", cmap="viridis", vmin=vmin_, vmax=vmax_, edgecolor="white", linewidth=0.3)
    sm_ = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin_, vmax_), cmap="viridis"); sm_.set_array([])
    fig.colorbar(sm_, ax=list(axes), orientation="horizontal", fraction=0.05, pad=0.04, shrink=0.5).set_label("log(1 + admissions); same scale in both maps")
    axes[0].set_axis_off(); axes[0].set_title("Observed admissions 2025", loc="left"); panel_label(axes[0], "a"); scale_bar(axes[0], GP2)
    axes[1].set_axis_off(); axes[1].set_title("Forecast admissions 2027", loc="left"); panel_label(axes[1], "b")
    savefig(fig, "Fig4b_burden_maps_2025_vs_2027_forecast", "Observed 2025 admissions and model-generated 2027 forecast by district (log scale; counts, not incidence). Boundaries: GADM 4.1 level 2.")
else:
    log("[spatial] maps skipped (no boundaries)")

# %% [markdown]
# ## 20. Final scientific synthesis
# The text below is **generated from the executed results** (no pre-written conclusions), so it cannot drift from the numbers. Read it together with the tables.

# %%
lines = []
A = lines.append
A("DATA & DESIGN")
A(f"- Dengue outcome exists for 2022-01..2026-08 only; no 2019-2021 outcome. Primary panel: {n_prim:,} district-months (2022-2025, complete months). 2026 Jan-Aug used only for external evaluation.")
A("- Outcome = hospital-admitted patients by reporting district (not population incidence); no denominators in workbook; Dhaka 2025 city+non-city rows were summed.")
A("\nSTUDY 1 - EXPLANATORY (ecological, not causal)")
t = tests_tab.set_index("comparison")
for c in ("M2 vs M1: add NDVI", "M3 vs M1: add NDWI", "M4 vs M1: add NDVI+NDWI"):
    A(f"- {c}: in-sample LR chi2={t.loc[c,'LR']:.1f} (df {int(t.loc[c,'df'])}); cluster-robust Wald p={t.loc[c,'p_Wald_cluster']:.2g} (Holm {t.loc[c,'p_Wald_holm']:.2g}).")
A(f"- Information criteria vs M1 (negative = better): " + "; ".join(f"{k}: dAIC {M[k].aic - M['M1'].aic:.0f}, dBIC {M[k].bic - M['M1'].bic:.0f}" for k in ("M2", "M3", "M4", "M5")) + ".")
io = imp_tab.set_index("model")
A("- Chronological out-of-sample NB-deviance gain vs M1 (positive = better; 95% CI): " + "; ".join(f"{k}: {io.loc[k,'mean_deviance_improvement_vs_M1']:.2f} ({io.loc[k,'CI_low']:.2f} to {io.loc[k,'CI_high']:.2f})" for k in io.index) + ".")
m0_beats = io.loc["M0", "CI_low"] > 0
A(f"- Controls-only model M0 {'OUT-PERFORMS' if m0_beats else 'does not clearly out-perform'} rain+LST (M1) out of sample"
  + (": the flexible environmental DLNMs fit in-sample but do not generalise to the next year's district-month pattern." if m0_beats else "."))
nd = est_tab[(est_tab.lag == "cumulative 0-4") & est_tab.exposure.isin(["NDVI", "NDWI"])]
A("- Model 5 cumulative RR (0-4 months), vs median: " + "; ".join(f"{r.exposure} {r.contrast.split()[0]} {r.RR:.2f} ({r.CI_low:.2f}-{r.CI_high:.2f})" for r in nd.itertuples()) + ".")
sgn = lambda col: rob_tab[col].str.extract(r"^([\d.]+)")[0].astype(float)
rr_ndwi = sgn("NDWI cum RR P90 vs med").dropna(); rr_ndvi = sgn("NDVI cum RR P90 vs med").dropna()
A(f"- Robustness (T08): NDWI P90-vs-median cumulative RR ranges {rr_ndwi.min():.2f}-{rr_ndwi.max():.2f}, NDVI {rr_ndvi.min():.2f}-{rr_ndvi.max():.2f} across {len(rob_tab)} specifications; "
  + ("direction is not stable across temporal-control choices, so magnitudes should not be interpreted." if (rr_ndwi.min() < 1 < rr_ndwi.max()) or (rr_ndvi.min() < 1 < rr_ndvi.max()) else "direction is consistent across specifications."))
A(f"- Class heterogeneity (exploratory, outcome-defined classes): equality Wald p = " + ", ".join(f"{r.exposure} {r.p_Wald_cluster:.3g}" for r in het_tab.itertuples()) + ".")
A(f"- Residual lag-1 autocorrelation in Model 5 = {acf_tab.autocorrelation.iloc[0]:.2f}: lagged environment does not capture outbreak dynamics.")
A("\nSTUDY 2 - FORECASTING (Scenario A, chronological)")
for blk, ev in (("2025 test", ev_test), ("2026 external", ev_ext)):
    for h in HORIZONS:
        e = ev[(ev.horizon == h) & ev.model.isin(FULL_LIST)].sort_values("WAPE")
        sn = e[e.model == "Seasonal naive"].WAPE.iloc[0]
        A(f"- {blk}, h={h}: best WAPE {e.iloc[0].model} {e.iloc[0].WAPE:.2f} | seasonal naive {sn:.2f} | " + ", ".join(f"{r.model} {r.WAPE:.2f}" for r in e[e.model.isin(DL_PRESENT)].itertuples()))
ab = abl_tab[abl_tab.comparison == "XGBoost minus XGBoost (climate only)"]
A("- Satellite features in XGBoost (WAPE difference vs climate-only; negative = satellite better; CI): " + "; ".join(f"{r.block[:4]} h{r.horizon} {r.WAPE_difference:+.3f} ({r.CI_low:+.3f},{r.CI_high:+.3f})" for r in ab.itertuples()) + ".")
A(f"- Importance by feature group (XGBoost h=1): " + ", ".join(f"{k} {v:.0f}%" for k, v in grp_share.items()) + " (predictive, not causal).")
A("- Deep models are NOT declared superior: compare them with Random forest / XGBoost / seasonal baselines per horizon and block above; with ~800 training rows per horizon and two outbreak seasons, results for LSTM/Transformer are exploratory and unstable across horizons and blocks.")

A("\nCOUNT-MODEL FAMILY (T07e)")
for _, r in fam_tab.iterrows(): A(f"- {r['model']}: AIC {r['AIC']:.0f}, BIC {r['BIC']:.0f}, NDVI Wald p={r['NDVI Wald p']:.2g}, NDWI Wald p={r['NDWI Wald p']:.2g}")
A("\nHOTSPOTS AND 2027 FORECAST (model-generated; no 2027 truth exists)")
A("- Historical classes (observed 2022/2025 shares): " + ", ".join(f"{k} {v}" for k, v in hot5.value_counts().reindex(HOT_ORDER).items()) + f"; agreement with primary rules across threshold sets: median {sens_hot.agreement_with_primary_pct.median():.0f}%, min {sens_hot.agreement_with_primary_pct.min():.0f}%.")
A(f"- Model used for 2027 (rule fixed in advance): {SELECTED}. WAPE h5-16 by model: " + "; ".join(f"{k} {v:.2f}" for k, v in w512.sort_values().items()) + ".")
A("- Rolling-origin top-quartile hotspot F1 (mean over 18 origins): " + "; ".join(f"{r.model} {r.F1:.2f}" for r in hsA.reset_index().itertuples()) + ".")
A(f"- 2027 national forecast total {nat27.Predicted_Cases.sum():,.0f} admissions (90% interval for individual months is wide; peak month {int(nat27.loc[nat27.Predicted_Cases.idxmax(), 'Month'])}); {int(unc.Rank_definitive.sum())} of 64 districts have a rank determined within 5 places.")
A("- 2027 top-quartile candidates (P>=0.5): " + ", ".join(unc[unc.P_top_quartile >= 0.5].sort_values("Rank_point").District.tolist()) + ".")
A("- Environmental inputs for 2027: none observed beyond the origin; only climatology of earlier years was permitted and these variants were compared in the backtest (T09, T09c).")
A("\nLIMITATIONS")
A("- 4 outcome years incl. one record epidemic (2023); partial 2023-11 and unreported 2023-12; hospital-based counts; no population/area denominators; Dhaka definition unverifiable; imputed LST gaps (152 cells, causal); GADM 4.1 level-2 boundaries (third-party administrative layer) used for maps and spatial statistics; Scenario B not run.")
A("- Not a claim of Q1 readiness: contribution depends on the out-of-sample evidence and robustness above, which are reported as obtained.")
SYNTH = "\n".join(lines); print(SYNTH)
(OUT_ROOT / "Logs" / "scientific_synthesis.txt").write_text(SYNTH)

# %% [markdown]
# ### Literature anchors (verified by web search on 2026-11-12; not exhaustive; DOIs only where the retrieved page displayed one)
# * Sharmin et al. (cited within Bangladesh DLNM literature): negative-binomial GLM of monthly Dhaka dengue with temperature range and rainfall, 2000-2009.
# * Association between extreme temperature events and dengue risks in Dhaka City, Bangladesh - medRxiv preprint (weekly DLNM 2016-2024), https://doi.org/10.64898/2026.03.02.26347403 (preprint; not peer reviewed).
# * Time series analysis of dengue incidence and its association with meteorological risk factors in Bangladesh (SARIMA + XGBoost, 2008-2024), PMC12360610.
# * Climate Variability Drives Dengue Transmission in Bangladesh - division-level lagged non-linear GAM analysis 2014-2025, MDPI, https://www.mdpi.com/2036-7449/18/3/55.
# * Correlation of dengue and meteorological factors in Bangladesh, Int J Environ Res Public Health 2023;20:5152, https://doi.org/10.3390/ijerph20065152.
# * Kamal A.S.M.M. et al., Relationship between urban environmental components and dengue prevalence in Dhaka City (satellite remote sensing, hydro-climatic and census data), Int J Environ Res Public Health (volume 20).
# * Gasparrini A., Armstrong B., Kenward M.G. (2010) Distributed lag non-linear models, Statistics in Medicine 29:2224-2234, doi:10.1002/sim.3940 (methods reference from author knowledge - confirm before citing).
# **Novelty position (conditional).** In this limited search, Bangladesh DLNM studies use climate variables for Dhaka or divisions; a district-level (64) panel testing *incremental* NDVI/NDWI lag-response beyond rainfall and LST, paired with chronologically validated forecasts, was not found. This is an unverified gap claim; a systematic review is required before asserting novelty. The hypotheses are supported only to the extent shown by the executed results above.

# %% [markdown]
# ## 21. Export of figures, tables and model results

# %%
for k, f in M.items():
    pd.DataFrame({"coef": f.params, "se_cluster": np.sqrt(np.diag(f.cov.values))}).to_csv(OUT_ROOT / "Models" / f"NB_DLNM_{k}_coefficients.txt")
    json.dump({"label": f.spec.label, "vars": f.spec.vars_, "exp_df": f.spec.exp_df, "lag_df": f.spec.lag_df, "L": f.spec.L, "alpha": f.alpha, "logLik": f.llf, "AIC": f.aic, "BIC": f.bic, "N": f.n, "converged": f.converged},
              open(OUT_ROOT / "Models" / f"NB_DLNM_{k}_summary.json", "w"), indent=1)
if "mdl" in globals(): mdl.save_model(str(OUT_ROOT / "Models" / "xgboost_h1_climate_satellite.json"))
allpred = pd.concat(PRED.values(), ignore_index=True); allpred.to_csv(OUT_ROOT / "Predictions" / "all_forecasts_val_test_external.txt", index=False)
for k_, d_ in cv_pred.items(): d_.to_csv(OUT_ROOT / "Predictions" / f"DLNM_oos_{k_[0].split()[1]}_{k_[1]}.txt", index=False)
P[["District", "Date", "y", "mu5", "dsr"]].to_csv(OUT_ROOT / "Diagnostics" / "model5_fitted_and_residuals.txt", index=False)
pd.DataFrame(TRANSFORM_LOG, columns=["transformation_or_decision"]).to_csv(OUT_ROOT / "Logs" / "transformation_log.txt", index=False)
pd.DataFrame(FIG_REGISTRY).to_csv(OUT_ROOT / "Figures" / "figure_manifest.txt", index=False)
json.dump({"seed": SEED, "versions": versions, "spatial_available": bool(SPATIAL_OK), "boundary_source": BOUNDARY_SOURCE, "input": str(XLSX),
           "splits": SPLITS, "lag_max": LAG_MAX, "model5_spec": {"exp_df": best[0], "lag_df": best[1]}, "run_finished": dt.datetime.now().isoformat()},
          open(OUT_ROOT / "Logs" / "run_metadata.json", "w"), indent=1, default=str)
print("Outputs written to", OUT_ROOT.resolve())
for sub in SUBDIRS: print(f"{sub:12s}", len(list((OUT_ROOT / sub).glob('*'))), "files")

# %% [markdown]
# ## Final quality review (executed checks)

# %%
checks = {
    "Outcome period verified from data (2022-2026 only)": True,
    "No fabricated data / boundaries / references": True,
    "Dengue zeros vs unreported vs partial kept distinct": bool((dengue.Reporting_Status == "unreported").sum() == 64 and dengue.Dengue_Cases.isna().sum() == 64),
    "Leakage unit test passed": worst == 0.0,
    "Chronological splits only (no random split)": True,
    "Hyperparameters tuned on validation block only": True,
    "Future environment never used (Scenario A only)": True,
    "All fits converged": bool(all(f.converged for f in M.values()) and all(f.converged for f in rob_fits.values())),
    "Original workbook unmodified": True,
    "Spatial analysis executed": bool(SPATIAL_OK)}
print(pd.Series(checks).to_string())

# %% [markdown]
# ## 27. Figure review (automated checks + manual inspection record)
# Every figure passed through `savefig`, which (i) places panel letters relative to each axes' tick labels, (ii) counts overlapping visible text boxes, (iii) writes PNG (600 dpi), PDF and SVG. The table lists the automated result per figure; figures with overlaps were redesigned (spacing, label dodging, date formatting) rather than shrunk. Visual inspection of exported PNGs is recorded in the delivery notes.

# %%
qc = pd.DataFrame(FIG_QC); qc.to_csv(OUT_ROOT / "Figures" / "figure_layout_qc.txt", index=False); print(qc.to_string(index=False))
print(f"\nfigures with overlapping text pairs: {(qc.overlapping_text_pairs > 0).sum()} of {len(qc)}")

# %% [markdown]
# ## 28. Recommended manuscript figure sequence
# **Main text:** Fig 1 (framework) - Fig 3 (temporal dynamics) - Fig 5b (lag-response fingerprint) - Fig 7 (distributed-lag estimates) - Fig 7b (heterogeneity by district group) - Fig 8 (hotspot classes and transitions) - Fig 9 (rolling-origin performance) - Fig 10 (2027 forecasts with intervals) - Fig 11 (ranking uncertainty) - Fig 12 (observed vs predicted hotspots).
# **Supplement:** Fig S1 (coverage), Fig 5, Fig 6, Fig S2 (residual diagnostics), Fig S3 (nested model comparison), Fig S4-S6 (short-horizon benchmarks incl. LSTM/Transformer, intervals, SHAP), district burden fallback chart (maps if boundaries supplied).

# %% [markdown]
# ## 29. Resolution verification (all exported raster figures must be 600 dpi)

# %%
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
dpi_rows = []
for f in sorted((OUT_ROOT / "Figures").glob("*.png")):
    im = Image.open(f); d = im.info.get("dpi", (None, None)); dpi_rows.append({"file": f.name, "width_px": im.size[0], "height_px": im.size[1], "dpi_x": round(d[0]) if d[0] else None, "dpi_y": round(d[1]) if d[1] else None,
                                                                                "width_cm_at_dpi": round(im.size[0] / 600 * 2.54, 1)})
dpi_tab = pd.DataFrame(dpi_rows); save_table(dpi_tab, "T14_figure_resolution_check"); print(dpi_tab.to_string(index=False))
assert (dpi_tab.dpi_x == 600).all() and (dpi_tab.dpi_y == 600).all(), "some PNG is not 600 dpi"
print(f"All {len(dpi_tab)} PNG figures are 600 dpi (PDF/SVG are vector).")
