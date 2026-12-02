"""Fig. 6 - Model-generated 2027 outlook: hotspot ranking and maps (seasonal naive).

Sources (Dengue_Research_Outputs):
  Predictions/forecast_2027_district_ranking_uncertainty.txt
      Rank_point, Rank_lo5, Rank_hi95, P_top_quartile, Historical_Class, Forecast_2027_Class
  Tables/T11b_district_2027_ranking_and_hotspot_classification.docx  (cross-check, same values)
  Tables/T11_district_hotspot_classification_historical.docx          (cross-check of historical class)
  Boundaries: bangladesh_adm2_districts_gadm41_simplified.geojson (GADM 4.1; 'District', 'Division')
  Context:    Natural Earth 1:10m admin-0 countries
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer
from fig56_style import setup, read_docx_table, save, OUT, PRED
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Polygon as MPoly
from matplotlib.lines import Line2D
import matplotlib as mpl

setup()
os.makedirs(os.path.join(OUT, "_review"), exist_ok=True)

# ---------------------------------------------------------------- data
rk = pd.read_csv(os.path.join(PRED, "forecast_2027_district_ranking_uncertainty.txt"), sep="\t")
t11b = read_docx_table("T11b_district_2027_ranking_and_hotspot_classification").set_index("District")
t11 = read_docx_table("T11_district_hotspot_classification_historical").set_index("District")
r = rk.set_index("District")
assert len(r) == 64
for c in ["Rank_point", "Rank_lo5", "Rank_hi95", "P_top_quartile"]:
    assert np.allclose(r[c], t11b.loc[r.index, c].astype(float), atol=1e-3), c
assert (r.Forecast_2027_Class == t11b.loc[r.index, "Forecast_2027_Class"]).all()
assert (r.Historical_Class == t11.loc[r.index, "Hotspot_Class"]).all()

CLASSES = ["Persistent high burden", "Emerging high burden", "Increasing burden",
           "Declining burden", "Stable / lower burden"]
CFILL = {"Persistent high burden": "#A50F15", "Emerging high burden": "#EF6548",
         "Increasing burden": "#FDBB84", "Declining burden": "#6BAED6",
         "Stable / lower burden": "#E3E3E3"}
CLINE = dict(CFILL, **{"Stable / lower burden": "#9E9E9E", "Increasing burden": "#F59A4F"})
CLABEL = {"Persistent high burden": "Persistent high", "Emerging high burden": "Emerging high",
          "Increasing burden": "Increasing", "Declining burden": "Declining",
          "Stable / lower burden": "Stable or lower"}

g = gpd.read_file(os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'boundaries', 'bangladesh_adm2_districts_gadm41_simplified.geojson'))
g = g.to_crs(32646).merge(rk, on="District", how="left", validate="1:1")
assert g.P_top_quartile.notna().all()
# close slivers between simplified district polygons before dissolving (display only)
_gb = g[["Division", "geometry"]].copy(); _gb["geometry"] = _gb.buffer(400)
div = _gb.dissolve("Division"); div["geometry"] = div.buffer(-400)
nation = _gb.dissolve(); nation["geometry"] = nation.buffer(-400)

x0, y0, x1, y1 = g.total_bounds
PADX, PADY = 22000, 18000
EXT = (x0 - PADX, x1 + PADX, y0 - PADY, y1 + PADY)
world = gpd.read_file('zip://' + os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'boundaries', 'ne_10m_admin_0_countries.zip').replace(os.sep, '/'))
clipbox = gpd.GeoSeries([box(86.5, 19.5, 94.5, 28.0)], crs=4326)
nb = world[world.ADM0_A3 != "BGD"].clip(clipbox.iloc[0]).to_crs(32646)
to_ll = Transformer.from_crs(32646, 4326, always_xy=True)
to_xy = Transformer.from_crs(4326, 32646, always_xy=True)


def graticule(ax, left=True, bottom=True):
    xs0, xs1, ys0, ys1 = EXT
    # meridians intersecting the bottom frame
    lat = np.linspace(19, 28, 400)
    if bottom:
        pos, lab = [], []
        for lon in [89, 90, 91, 92]:
            X, Y = to_xy.transform(np.full_like(lat, lon), lat)
            xb = np.interp(ys0, Y, X)
            if xs0 < xb < xs1:
                pos.append(xb); lab.append(f"{lon}\u00b0E")
        ax.set_xticks(pos, lab)
    else:
        ax.set_xticks([])
    if left:
        lon = np.linspace(86, 95, 400)
        pos, lab = [], []
        for la in [21, 22, 23, 24, 25, 26]:
            X, Y = to_xy.transform(lon, np.full_like(lon, la))
            yl = np.interp(xs0, X, Y)
            if ys0 < yl < ys1:
                pos.append(yl); lab.append(f"{la}\u00b0N")
        ax.set_yticks(pos, lab)
    else:
        ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(length=2.5, width=0.6, labelsize=6.5, pad=1.5)
    if left:
        for t in ax.get_yticklabels():
            t.set_rotation(90); t.set_va("center")


def basemap(ax):
    ax.set_facecolor("#EAF2F8")
    nb.plot(ax=ax, facecolor="#EDEDED", edgecolor="#BBBBBB", lw=0.4, zorder=1)
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6); s.set_color("#222222")


def overlay(ax):
    div.boundary.plot(ax=ax, color="#222222", lw=0.6, zorder=4)
    nation.boundary.plot(ax=ax, color="#222222", lw=0.5, zorder=4)


def context_labels(ax, big=True):
    kw = dict(fontsize=6.5, color="#7A7A7A", style="italic", ha="center", va="center", zorder=6)
    ax.text(EXT[0] + 40000, 2450000, "INDIA", **kw)
    ax.text(EXT[1] - 30000, 2930000, "INDIA", **kw)
    ax.text(EXT[1] - 28000, 2335000, "MYAN-\nMAR", **dict(kw, linespacing=0.9))
    ax.text(195000, 2330000, "Bay of\nBengal", **dict(kw, color="#5B87A6", linespacing=0.9))


def scalebar_north(ax, km=100):
    xs = EXT[0] + 22000
    ys = EXT[2] + 26000
    ax.plot([xs, xs + km * 1000], [ys, ys], color="#222222", lw=1.6, solid_capstyle="butt",
            zorder=7)
    for xx in (xs, xs + km * 500, xs + km * 1000):
        ax.plot([xx, xx], [ys, ys + 6000], color="#222222", lw=0.6, zorder=7)
    ax.text(xs, ys + 9000, "0", fontsize=6.5, ha="center", va="bottom", zorder=7)
    ax.text(xs + km * 1000, ys + 9000, f"{km} km", fontsize=6.5, ha="center", va="bottom",
            zorder=7)
    # north arrow (bottom-left, above the scale bar, over India)
    ax_ = EXT[0] + 30000
    ay = EXT[2] + 62000
    ax.add_patch(MPoly([[ax_ - 9000, ay], [ax_, ay + 34000], [ax_ + 9000, ay], [ax_, ay + 9000]],
                       closed=True, fc="#222222", ec="none", zorder=7))
    ax.text(ax_, ay + 38000, "N", fontsize=7, ha="center", va="bottom", fontweight="bold",
            zorder=7)


# ---------------------------------------------------------------- figure
FW, FH = 6.85, 7.75
fig = plt.figure(figsize=(FW, FH))
mw = (EXT[1] - EXT[0]) / (EXT[3] - EXT[2])  # map width/height
# row 1: (a) rank plot | (b) probability map
mapH1 = 3.35
TOP = 0.30
axb = fig.add_axes([1 - (mapH1 * mw + 0.62) / FW, 1 - (TOP + mapH1) / FH,
                    mapH1 * mw / FW, mapH1 / FH])
axa = fig.add_axes([0.98 / FW, 1 - (TOP + mapH1) / FH + 0.42 / FH,
                    (FW - mapH1 * mw - 0.62 - 0.98 - 0.95) / FW, (mapH1 - 0.42) / FH])
# row 2: (c) observed class | 2027 outlook class | legend
mapH2 = 3.35
row2_top = 1 - (TOP + mapH1 + 0.42) / FH
axc1 = fig.add_axes([0.36 / FW, row2_top - mapH2 / FH, mapH2 * mw / FW, mapH2 / FH])
axc2 = fig.add_axes([(0.36 + mapH2 * mw + 0.12) / FW, row2_top - mapH2 / FH,
                     mapH2 * mw / FW, mapH2 / FH])

# (a) rank and 90% rank interval, 20 highest-ranked districts
top = rk.sort_values("Rank_point").head(20).reset_index(drop=True)
yy = np.arange(len(top))[::-1]
for y, (_, d) in zip(yy, top.iterrows()):
    col = CLINE[d.Forecast_2027_Class]
    axa.plot([d.Rank_lo5, d.Rank_hi95], [y, y], color=col, lw=2.2, solid_capstyle="round",
             alpha=0.9, zorder=2)
    axa.plot(d.Rank_point, y, "o", ms=3.8, mfc="white", mec="#222222", mew=0.7, zorder=3)
    axa.text(1.02, y, f"{d.P_top_quartile:.2f}", transform=axa.get_yaxis_transform(),
             ha="left", va="center", fontsize=7)
axa.text(1.02, len(top) - 0.3, "P(top\nquartile)", transform=axa.get_yaxis_transform(),
         ha="left", va="bottom", fontsize=6.5, style="italic", linespacing=0.9)
axa.axvline(16.5, color="#555555", lw=0.7, ls=(0, (1, 1.5)), zorder=1)
axa.text(17.3, -1.45, "top-quartile cut-off\n(rank \u2264 16)", fontsize=6.5, color="#555555",
         ha="left", va="center", linespacing=0.95)
axa.set_yticks(yy, top.District)
axa.set_ylim(-2.2, len(top) - 0.4)
axa.set_xlim(0, 50)
axa.set_xticks([1, 10, 20, 30, 40, 50])
axa.set_xlabel("2027 rank by outlook admissions\n(point and 90% rank interval; 1 = highest)")
axa.tick_params(axis="y", length=0, pad=2)
axa.grid(axis="x", color="#E6E6E6", lw=0.5); axa.set_axisbelow(True)

# (b) P(top quartile) map
bounds = np.round(np.arange(0, 1.01, 0.1), 1)
cmap = ListedColormap(mpl.colormaps["YlOrRd"](np.linspace(0.04, 0.96, 10)))
norm = BoundaryNorm(bounds, cmap.N)
basemap(axb)
g.plot(ax=axb, column="P_top_quartile", cmap=cmap, norm=norm, edgecolor="white",
       lw=0.25, zorder=2)
overlay(axb)
halo = [pe.withStroke(linewidth=1.6, foreground="white")]
LPOS = {"Rangpur": (110000, 2880000), "Rajshahi": (70000, 2735000),
        "Mymensingh": (250000, 2790000), "Sylhet": (395000, 2745000),
        "Dhaka": (190000, 2650000), "Khulna": (100000, 2565000),
        "Barisal": (215000, 2420000), "Chittagong": (372000, 2580000)}
for k, (xx, yv) in LPOS.items():
    axb.text(xx, yv, k, fontsize=6.5, ha="center", va="center", color="#111111",
             path_effects=halo, zorder=8)
context_labels(axb); scalebar_north(axb); graticule(axb)
cax = fig.add_axes([axb.get_position().x1 + 0.10 / FW, axb.get_position().y0 + 0.35 / FH,
                    0.09 / FW, (mapH1 - 0.7) / FH])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                  ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
cb.set_label("P(top quartile of 2027 admissions)", fontsize=7, labelpad=3)

# (c) historical vs 2027 class maps
for ax, col, ttl in [(axc1, "Historical_Class", "Observed, 2022\u20132025"),
                     (axc2, "Forecast_2027_Class", "2027 model-generated outlook")]:
    basemap(ax)
    g.plot(ax=ax, color=g[col].map(CFILL), edgecolor="white", lw=0.25, zorder=2)
    overlay(ax)
    context_labels(ax)
    ax.text(0.5, 1.012, ttl, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5)
scalebar_north(axc1); scalebar_north(axc2)
graticule(axc1); graticule(axc2, left=False)

# class legend (right of row 2), with counts per map
nh = r.Historical_Class.value_counts(); nf = r.Forecast_2027_Class.value_counts()
handles = [Patch(fc=CFILL[c], ec="#777777", lw=0.4) for c in CLASSES]
labels = [f"{CLABEL[c]}" for c in CLASSES]
lx = axc2.get_position().x1 + 0.10 / FW
leg = fig.legend(handles, labels, loc="upper left",
                 bbox_to_anchor=(lx, axc2.get_position().y1 - 0.25 / FH),
                 title="Hotspot class", title_fontsize=7, handlelength=1.4, handleheight=1.1,
                 labelspacing=0.7, borderaxespad=0)
leg._legend_box.align = "left"
# count table under legend
cnt = "Districts (observed / 2027)\n" + "\n".join(
    f"{CLABEL[c]}: {nh.get(c, 0)} / {nf.get(c, 0)}" for c in CLASSES)
fig.text(lx, axc2.get_position().y0 + 0.75 / FH, cnt, fontsize=6.5, va="bottom", ha="left",
         linespacing=1.35, color="#333333")

# panel letters
fig.canvas.draw()
rd = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
def tb(ax): return inv.transform(ax.get_tightbbox(rd))
ya = axa.get_position().y1
fig.text(0.006, 1 - 0.06 / FH, "(a)", fontsize=9, fontweight="bold", va="top")
fig.text(tb(axb)[0][0] - 0.005, 1 - 0.06 / FH, "(b)", fontsize=9, fontweight="bold", va="top")
fig.text(0.006, axc1.get_position().y1 + 0.30 / FH, "(c)", fontsize=9, fontweight="bold",
         va="top")

save(fig, "Fig6_outlook_2027")
print(top[["District", "Rank_point", "Rank_lo5", "Rank_hi95", "P_top_quartile",
           "Forecast_2027_Class"]].to_string())
print(pd.crosstab(r.Historical_Class, r.Forecast_2027_Class))
