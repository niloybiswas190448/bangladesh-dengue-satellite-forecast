"""Figure 1 - Study area: location, divisions, cumulative dengue admissions, national monthly series.
Run with:  python -I make_fig1.py
"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box, Point
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.patches import Rectangle, Polygon as MplPolygon, FancyArrow
import matplotlib.dates as mdates

HERE = os.path.dirname(os.path.abspath(__file__))
FONTDIR = os.path.join(os.path.dirname(HERE), 'fonts')
for f in [os.path.join(FONTDIR, 'cambria_regular.ttf'), r'C:\Windows\Fonts\cambriab.ttf',
          r'C:\Windows\Fonts\cambriai.ttf', r'C:\Windows\Fonts\cambriaz.ttf']:
    fm.fontManager.addfont(f)
plt.rcParams.update({
    'font.family': 'Cambria', 'font.size': 7, 'axes.labelsize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Cambria',
})

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
GJ = os.path.join(ROOT, 'boundaries', 'bangladesh_adm2_districts_gadm41.geojson')
NE_CTRY = 'zip://' + os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'boundaries', 'ne_10m_admin_0_countries.zip').replace(os.sep, '/')
NE_RIV = 'zip://' + os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'boundaries', 'ne_10m_rivers_lake_centerlines.zip').replace(os.sep, '/')
DATA = os.path.join(ROOT, 'outputs', 'Diagnostics', 'dengue_harmonised_long.txt')
CRS = 'EPSG:32646'

# ---------------- colours / line weights ----------------
SEA = '#EAF2F8'
NEIGH = '#EDEDED'
NEIGH_EDGE = '#BBBBBB'
RIVER = '#5B9BD5'
DIST_LW, DIV_LW = 0.25, 0.6
DIV_COL = {  # muted qualitative pastels
    'Rangpur': '#D7E7C1', 'Rajshahi': '#F2D3C9', 'Mymensingh': '#E0D3EA', 'Sylhet': '#C6E2E3',
    'Dhaka': '#F3E3B3', 'Khulna': '#CFE0F0', 'Barisal': '#D3E8D6', 'Chittagong': '#F0D8E2',
}
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
GHALO = [pe.withStroke(linewidth=1.6, foreground=NEIGH)]

# ---------------- data ----------------
dist = gpd.read_file(GJ).to_crs(CRS)
assert len(dist) == 64
from shapely.geometry import Polygon as SPoly, MultiPolygon


def clean(g, tol=60, min_hole=2e6):
    """Close sub-100 m slivers left by dissolving GADM districts; drop sliver holes."""
    g = g.buffer(tol, join_style=2).buffer(-tol, join_style=2)
    polys = g.geoms if isinstance(g, MultiPolygon) else [g]
    out = [SPoly(p.exterior, [r for r in p.interiors if SPoly(r).area > min_hole]) for p in polys]
    return MultiPolygon(out) if len(out) > 1 else out[0]


div = dist.dissolve('Division').reset_index()
div['geometry'] = div.geometry.apply(clean)
bd = clean(dist.union_all())
# interior division lines only (coast/national border drawn separately, thinner)
div_lines = gpd.GeoSeries([div.boundary.union_all().difference(bd.boundary.buffer(400))], crs=CRS)
bd_line = gpd.GeoSeries([bd.boundary], crs=CRS)
# light simplification for plotting only (keeps PDF size reasonable; ~0.01 mm at print scale)
dist['geometry'] = dist.geometry.simplify(120)
div_lines = div_lines.simplify(120)
bd_line = bd_line.simplify(120)

df = pd.read_csv(DATA, sep='\t', parse_dates=['Date'])
comp = df[df.Reporting_Status == 'complete']
mism = set(comp.District) ^ set(dist.District)
assert not mism, f'District mismatch: {mism}'
tot = comp.groupby('District').Dengue_Cases.sum()
dist['total'] = dist.District.map(tot)
assert dist.total.notna().all()
top5 = tot.sort_values(ascending=False).head(5)
nat = comp.groupby('Date').Dengue_Cases.sum()
months = pd.date_range('2022-01-01', '2026-08-01', freq='MS')
nat = nat.reindex(months)                                # NaN where not complete -> gap

# ---------------- basemap ----------------
ext_ll = (87.85, 20.45, 92.85, 26.75)
tr = Transformer.from_crs('EPSG:4326', CRS, always_xy=True)
xs, ys = tr.transform([ext_ll[0], ext_ll[2], ext_ll[0], ext_ll[2]], [ext_ll[1], ext_ll[1], ext_ll[3], ext_ll[3]])
# rectangular projected frame around Bangladesh
bx0, by0, bx1, by1 = bd.bounds
pad_x, pad_y = 28e3, 22e3
X0, X1 = bx0 - pad_x, bx1 + pad_x
Y0, Y1 = by0 - pad_y - 10e3, by1 + pad_y
frame = box(X0, Y0, X1, Y1)

ctry = gpd.read_file(NE_CTRY)
ctry_ll = ctry.cx[80:100, 15:32]
nb = ctry_ll[ctry_ll.ADM0_A3 != 'BGD'].to_crs(CRS)
nb = nb[nb.intersects(frame.buffer(200e3))].copy()
nb['geometry'] = nb.geometry.buffer(2500).difference(bd).intersection(frame.buffer(50e3))
# fill sub-km slivers between NE land and GADM border with neighbour grey
riv = gpd.read_file(NE_RIV)
riv = riv.cx[86:95, 19:28].to_crs(CRS)
riv['geometry'] = riv.geometry.intersection(frame)
riv = riv[~riv.geometry.is_empty]
riv['geometry'] = riv.geometry.simplify(150)
nb['geometry'] = nb.geometry.simplify(300)


def degree_ticks(ax, lons, lats, left=True, bottom=True, right=False, top=False):
    """Place degree ticks where meridians/parallels cross the projected frame."""
    inv = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xx = np.linspace(x0, x1, 4000)
    yy = np.linspace(y0, y1, 4000)
    lon_b, _ = inv.transform(xx, np.full_like(xx, y0))
    lon_t, _ = inv.transform(xx, np.full_like(xx, y1))
    _, lat_l = inv.transform(np.full_like(yy, x0), yy)
    _, lat_r = inv.transform(np.full_like(yy, x1), yy)
    xt = [np.interp(l, lon_b, xx) for l in lons]
    yt = [np.interp(l, lat_l, yy) for l in lats]
    ax.set_xticks(xt); ax.set_xticklabels([f'{l:g}°E' for l in lons])
    ax.set_yticks(yt); ax.set_yticklabels([f'{l:g}°N' for l in lats])
    ax.tick_params(left=left, labelleft=left, bottom=bottom, labelbottom=bottom,
                   right=right, labelright=right, top=top, labeltop=top, pad=1.5)
    plt.setp(ax.get_yticklabels(), rotation=90, va='center')
    # faint graticule
    for l in lons:
        lat = np.linspace(19, 28, 200)
        gx, gy = tr.transform(np.full_like(lat, l), lat)
        ax.plot(gx, gy, color='#C8D3DC', lw=0.3, zorder=0.5, ls=(0, (2, 2)))
    for l in lats:
        lon = np.linspace(86, 94, 200)
        gx, gy = tr.transform(lon, np.full_like(lon, l))
        ax.plot(gx, gy, color='#C8D3DC', lw=0.3, zorder=0.5, ls=(0, (2, 2)))


def base(ax):
    ax.set_facecolor(SEA)
    nb.plot(ax=ax, color=NEIGH, edgecolor=NEIGH_EDGE, lw=0.4, zorder=1)
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
    ax.set_aspect('equal')
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6); s.set_color('#333333')
    degree_ticks(ax, [88, 89, 90, 91, 92], [21, 22, 23, 24, 25, 26])
    ax.set_xlabel(''); ax.set_ylabel('')


def lbl(ax, x, y, s, **kw):
    X, Y = tr.transform(x, y)
    return ax.text(X, Y, s, **kw)


def scalebar(ax, x_ll, y_ll, km=100):
    X, Y = tr.transform(x_ll, y_ll)
    h = 5e3
    for i, c in enumerate(['#333333', 'white']):
        ax.add_patch(Rectangle((X + i * km * 500, Y), km * 500, h, fc=c, ec='#333333', lw=0.5, zorder=6))
    for v in (0, 50, 100):
        ax.text(X + v * 1e3, Y + h + 4e3, f'{v}', ha='center', va='bottom', fontsize=6.5, zorder=6)
    ax.text(X + km * 1e3 + 8e3, Y + h / 2, 'km', ha='left', va='center', fontsize=6.5, zorder=6)


def north(ax, x_ll, y_ll):
    X, Y = tr.transform(x_ll, y_ll)
    w, hgt = 9e3, 26e3
    ax.add_patch(MplPolygon([(X - w, Y), (X, Y + hgt), (X, Y + hgt * 0.32)], closed=True,
                            fc='#333333', ec='#333333', lw=0.4, zorder=6))
    ax.add_patch(MplPolygon([(X + w, Y), (X, Y + hgt), (X, Y + hgt * 0.32)], closed=True,
                            fc='white', ec='#333333', lw=0.4, zorder=6))
    ax.text(X, Y + hgt + 3e3, 'N', ha='center', va='bottom', fontsize=7.5, fontweight='bold', zorder=6)


def rivers(ax):
    riv.plot(ax=ax, color=RIVER, lw=0.55, zorder=3)


def boundaries(ax):
    dist.boundary.plot(ax=ax, color='white', lw=DIST_LW, zorder=4)
    div_lines.plot(ax=ax, color='#5E5E5E', lw=DIV_LW, zorder=4.5)
    bd_line.plot(ax=ax, color='#6A6A6A', lw=0.4, zorder=4.6)


# ---------------- figure ----------------
W, H = 6.85, 6.70
fig = plt.figure(figsize=(W, H))
mw = 3.08                                        # map width in inches
mh = mw * (Y1 - Y0) / (X1 - X0)
lm, gap = 0.36, 0.20
top = 0.24
axA = fig.add_axes([lm / W, 1 - (top + mh) / H, mw / W, mh / H])
axB = fig.add_axes([(lm + mw + gap) / W, 1 - (top + mh) / H, mw / W, mh / H])
c_h = 1.30
axC = fig.add_axes([0.62 / W, 0.36 / H, (W - 0.62 - 0.20) / W, c_h / H])

# ---- (a) divisions ----
base(axA)
dist.assign(c=dist.Division.map(DIV_COL)).plot(ax=axA, color=dist.Division.map(DIV_COL), lw=0, zorder=2)
rivers(axA)
boundaries(axA)
# division labels (manual anchor points in lon/lat, chosen to sit in open space)
div_lab = {
    'Rangpur': (89.18, 25.80), 'Rajshahi': (88.78, 24.62), 'Mymensingh': (90.42, 24.93),
    'Sylhet': (91.70, 24.62), 'Dhaka': (90.05, 23.72), 'Khulna': (89.30, 22.75),
    'Barisal': (90.30, 22.42), 'Chittagong': (91.95, 22.62),
}
for k, (x, y) in div_lab.items():
    lbl(axA, x, y, k, ha='center', va='center', fontsize=7, fontweight='bold', color='#3A3A3A',
        path_effects=HALO, zorder=7)
# Dhaka capital
dx, dy = tr.transform(90.4125, 23.8103)
axA.plot(dx, dy, marker='*', ms=7.5, mfc='#B2182B', mec='white', mew=0.5, zorder=8)
axA.annotate('Dhaka city', (dx, dy), xytext=(4, 3), textcoords='offset points', fontsize=6.5,
             style='italic', color='#B2182B', path_effects=HALO, zorder=8)
# neighbours, sea
lbl(axA, 88.25, 23.05, 'INDIA', ha='center', va='center', fontsize=7, color='#8A8A8A', path_effects=GHALO, zorder=7)
lbl(axA, 90.55, 25.55, 'INDIA', ha='center', va='center', fontsize=7, color='#8A8A8A', zorder=7)
lbl(axA, 92.70, 21.05, 'MYANMAR', ha='center', va='center', fontsize=7, color='#8A8A8A',
    rotation=90, zorder=7)
lbl(axA, 89.75, 21.15, 'Bay of Bengal', ha='center', va='center', fontsize=8, style='italic',
    color='#5A7D99', zorder=7)
# rivers labels
rl = dict(fontsize=6.5, style='italic', color='#2B6CA3', path_effects=HALO, zorder=7)
lbl(axA, 89.05, 23.80, 'Ganges\n(Padma)', ha='center', va='center', rotation=0, **rl)
lbl(axA, 89.32, 25.08, 'Brahmaputra\n(Jamuna)', ha='center', va='center', rotation=0, **rl)
lbl(axA, 90.95, 22.95, 'Meghna', ha='center', va='center', rotation=0, **rl)
scalebar(axA, 88.05, 20.68)
north(axA, 88.25, 21.35)

# locator inset (South Asia)
ins_w = 1.02
axI = fig.add_axes([(lm + mw - ins_w - 0.035) / W, 1 - (top + ins_w * 0.98 + 0.035) / H, ins_w / W, ins_w * 0.98 / H])
LAEA = '+proj=laea +lat_0=22 +lon_0=84 +datum=WGS84 +units=m'
sa = ctry.cx[55:110, -5:45].to_crs(LAEA)
sa['geometry'] = sa.geometry.simplify(3000)
sa.plot(ax=axI, color='#E4E4E4', edgecolor='white', lw=0.25)
sa[sa.ADM0_A3 == 'BGD'].plot(ax=axI, color='#B2182B', lw=0)
trI = Transformer.from_crs('EPSG:4326', LAEA, always_xy=True)
cx0, cy0 = trI.transform(66, 5.5); cx1, cy1 = trI.transform(101, 36)
axI.set_xlim(trI.transform(67, 22)[0], trI.transform(100, 22)[0])
axI.set_ylim(trI.transform(84, 5.5)[1], trI.transform(84, 36.5)[1])
axI.set_facecolor(SEA)
axI.set_xticks([]); axI.set_yticks([]); axI.set_xlabel(''); axI.set_ylabel('')
for s in axI.spines.values():
    s.set_linewidth(0.6); s.set_color('#333333')
# main-map extent
fr = gpd.GeoSeries([frame], crs=CRS).to_crs(LAEA)
fr.boundary.plot(ax=axI, color='#333333', lw=0.5)
ix, iy = trI.transform(78.5, 20.5)
axI.text(ix, iy, 'INDIA', fontsize=6.5, ha='center', va='center', color='#8A8A8A')
ix, iy = trI.transform(87.5, 13.5)
axI.text(ix, iy, 'Bay of\nBengal', fontsize=6.5, ha='center', va='center', color='#5A7D99',
         style='italic', linespacing=0.9)

# ---- (b) cumulative admissions ----
base(axB)
axB.tick_params(labelleft=False, labelright=True, right=True, left=False)
plt.setp(axB.get_yticklabels(), rotation=90, va='center')
cmap = plt.get_cmap('YlOrRd')
cmap = ListedColormap(cmap(np.linspace(0.06, 1.0, 256)))
norm = LogNorm(vmin=100, vmax=3e5)
dist.plot(ax=axB, column='total', cmap=cmap, norm=norm, lw=0, zorder=2)
rivers_off = True
dist.boundary.plot(ax=axB, color='white', lw=DIST_LW, zorder=4)
div_lines.plot(ax=axB, color='#4A4A4A', lw=DIV_LW, zorder=4.5)
bd_line.plot(ax=axB, color='#6A6A6A', lw=0.4, zorder=4.6)
# top-five labels with leader lines; label positions in lon/lat
lab_pos = {
    'Dhaka': (91.72, 23.72), 'Manikganj': (88.33, 23.62), 'Chittagong': (92.35, 22.95),
    'Barisal': (91.10, 21.80), 'Barguna': (89.45, 21.52),
}
for i, (d, v) in enumerate(top5.items()):
    poly = dist.loc[dist.District == d, 'geometry'].iloc[0]
    p = poly.representative_point() if d != 'Dhaka' else Point(*tr.transform(90.30, 23.80))
    tx, ty = tr.transform(*lab_pos[d])
    axB.annotate(f'{d}\n{int(v):,}', (p.x, p.y), xytext=(tx, ty), textcoords='data',
                 ha='center', va='center', fontsize=6.5, linespacing=0.95, color='#222222',
                 path_effects=HALO, zorder=9,
                 arrowprops=dict(arrowstyle='-', lw=0.45, color='#222222', shrinkA=0, shrinkB=0))
    axB.plot(p.x, p.y, 'o', ms=1.8, color='#222222', zorder=9)
lbl(axB, 89.75, 21.15, 'Bay of Bengal', ha='center', va='center', fontsize=8, style='italic',
    color='#5A7D99', zorder=7)
lbl(axB, 92.70, 21.05, 'MYANMAR', ha='center', va='center', fontsize=7, color='#8A8A8A',
    rotation=90, zorder=7)
# colour bar inside the NE (India) corner
cax = fig.add_axes([(lm + mw + gap + mw - 1.30 - 0.08) / W, 1 - (top + 0.34) / H, 1.30 / W, 0.075 / H])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_ticks([100, 1000, 10000, 100000])
cb.set_ticklabels(['10$^2$', '10$^3$', '10$^4$', '10$^5$'])
cb.ax.tick_params(labelsize=6.5, width=0.5, length=2, pad=1)
cb.ax.minorticks_off()
cb.outline.set_linewidth(0.5)
cax.set_title('Admissions, 2022–2026\n(log scale)', fontsize=7, pad=2.5, linespacing=0.95)
bgx0 = (lm + mw + gap + mw - 1.30 - 0.08 - 0.10)
axB.add_patch(Rectangle((0, 0), 1, 1, transform=axB.transAxes, fc='none', ec='none'))

# ---- (c) national monthly series ----
axC.fill_between(nat.index, 0, nat.values / 1e3, color='#222222', alpha=0.10, lw=0, step=None)
axC.plot(nat.index, nat.values / 1e3, color='#222222', lw=1.3, marker='o', ms=1.8, zorder=3)
g0, g1 = pd.Timestamp('2023-10-16'), pd.Timestamp('2023-12-16')
axC.axvspan(g0, g1, color='#BBBBBB', alpha=0.35, lw=0, zorder=0)
ymax = np.nanmax(nat.values) / 1e3
axC.text(g1 + pd.Timedelta(days=12), ymax * 0.97, 'Nov 2023 partial,\nDec 2023 unreported', ha='left', va='top',
         fontsize=6.5, color='#555555', linespacing=0.95)
axC.set_xlim(pd.Timestamp('2021-12-01'), pd.Timestamp('2026-09-01'))
axC.set_ylim(0, ymax * 1.08)
axC.set_ylabel('Monthly admissions\n(thousands)', linespacing=0.95)
axC.xaxis.set_major_locator(mdates.YearLocator())
axC.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
axC.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
axC.tick_params(which='minor', length=1.5, width=0.5)
for s in ('top', 'right'):
    axC.spines[s].set_visible(False)
axC.grid(axis='y', color='#E6E6E6', lw=0.5, zorder=0)
axC.set_axisbelow(True)

# panel letters
for ax, s in [(axA, '(a)'), (axB, '(b)'), (axC, '(c)')]:
    bb = ax.get_position()
    fig.text(0.04 / W if ax is not axB else bb.x0 - 0.04 / W, bb.y1 + 0.05 / H, s,
             fontsize=9, fontweight='bold', ha='left', va='bottom')

for ax in (axA, axB, axI):
    ax.set_xlabel(''); ax.set_ylabel('')
out = os.path.join(HERE, 'Fig1_study_area')
fig.savefig(out + '.png', dpi=600)
fig.savefig(out + '.pdf')
print('top5:', top5.to_dict())
print('national total (complete months):', int(nat.sum()), 'months:', int(nat.notna().sum()))
print('map axes size (in):', mw, round(mh, 2))
