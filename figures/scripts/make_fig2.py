"""Generate Fig2_framework.drawio (association-versus-prediction framework)."""
import html, sys, os

OUT = sys.argv[1]

SLATE, BURG, TEAL, GREEN, OCHRE = "#4A5A6A", "#8B2F3C", "#1F6F78", "#2E6B4F", "#B7791F"
T_BURG, T_TEAL, T_SLATE = "#F7EDEF", "#E9F3F4", "#EEF1F4"
INK = "#2B2B2B"
FONT = "Cambria"
TS, BS, LS = 24, 22, 22  # title, body, edge-label px

cells = []
_id = [1]


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def esc(s):
    return html.escape(s, quote=True)


def label(title, sub=None, tc=INK, sc=INK, ts=TS, bs=BS):
    h = (f'<div style="font-variant:small-caps;font-weight:bold;font-size:{ts}px;'
         f'color:{tc};line-height:1.1;">{title}</div>')
    if sub:
        h += (f'<div style="font-size:{bs}px;color:{sc};line-height:1.15;'
              f'margin-top:4px;">{sub}</div>')
    return h


def vertex(x, y, w, h, value, style):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return dict(id=i, x=x, y=y, w=w, h=h)


BASE = f"html=1;whiteSpace=wrap;fontFamily={FONT};shadow=0;"


def box(x, y, w, h, title, sub, col, fill="#FFFFFF", tc=None, sc=INK, sw=1.6):
    st = (BASE + f"rounded=1;arcSize=8;absoluteArcSize=1;fillColor={fill};strokeColor={col};"
          f"strokeWidth={sw};align=center;verticalAlign=middle;spacing=6;")
    return vertex(x, y, w, h, label(title, sub, tc or col, sc), st)


def text(x, y, w, h, value, align="left", extra=""):
    st = (BASE + f"text;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;"
          f"spacing=0;{extra}")
    return vertex(x, y, w, h, value, st)


def edge(src, tgt, col, pts=(), sx=None, sy=None, tx=None, ty=None, lab="", loff=(0, 0),
         arrow=True, lw=1.8):
    i = nid()
    st = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
          f"strokeColor={col};strokeWidth={lw};fontFamily={FONT};fontSize={LS};fontStyle=2;"
          f"fontColor={col};labelBackgroundColor=none;"
          + (f"endArrow=block;endFill=1;endSize=9;" if arrow else "endArrow=none;")
          + "startArrow=none;")
    for k, v in (("exitX", sx), ("exitY", sy), ("entryX", tx), ("entryY", ty)):
        if v is not None:
            st += f"{k}={v:.4f};"
    if sx is not None:
        st += "exitDx=0;exitDy=0;exitPerimeter=0;"
    if tx is not None:
        st += "entryDx=0;entryDy=0;entryPerimeter=0;"
    p = "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts)
    arr = f'<Array as="points">{p}</Array>' if pts else ""
    off = f'<mxPoint x="{loff[0]}" y="{loff[1]}" as="offset"/>' if lab else ""
    cells.append(f'<mxCell id="{i}" value="{esc(lab)}" style="{st}" edge="1" parent="1" '
                 f'source="{src["id"]}" target="{tgt["id"]}"><mxGeometry relative="1" as="geometry">'
                 f'{arr}{off}</mxGeometry></mxCell>')


# ------------------------------------------------------------------ layout
PX0, PX1 = 0, 170           # panel column
LX0, LX1 = 260, 1000        # lanes
VX0, VX1 = 1120, 1280       # verdict column
IN_Y, IN_H = 44, 80         # input boxes
BUS_Y = 160
A_Y, P_Y, LANE_H = 200, 400, 180
BOX_H, BOX_W = 84, 205

# --- inputs
gee = vertex(LX0, 0, LX1 - LX0, 140, "",
             BASE + f"rounded=1;arcSize=6;absoluteArcSize=1;fillColor=none;strokeColor={SLATE};"
             "dashed=1;dashPattern=4 3;strokeWidth=1;")
text(LX0 + 14, 6, 400, 30,
     f'<span style="font-size:{BS}px;font-style:italic;color:{SLATE}">Google Earth Engine</span>')
adm = box(PX0, IN_Y, PX1 - PX0, IN_H, "Admissions", "DGHS hospitals", SLATE)
iw, ig = 225, 32
ix0 = LX0 + (LX1 - LX0 - 3 * iw - 2 * ig) / 2
rain = box(ix0, IN_Y, iw, IN_H, "Rainfall", "CHIRPS", SLATE)
lst = box(ix0 + iw + ig, IN_Y, iw, IN_H, "LST", "MODIS", SLATE)
spec = box(ix0 + 2 * (iw + ig), IN_Y, iw, IN_H, "Spectral indices", "NDVI · NDWI · NDBI", SLATE)

# --- panel (hub)
panel = vertex(PX0, A_Y, PX1 - PX0, P_Y + LANE_H - A_Y,
               label("District panel", "64 districts<br>monthly<br>2022–2026", "#FFFFFF", "#FFFFFF"),
               BASE + f"rounded=1;arcSize=8;absoluteArcSize=1;fillColor={SLATE};strokeColor={SLATE};"
                      "align=center;verticalAlign=middle;spacing=6;")
pcx = (PX0 + PX1) / 2
edge(adm, panel, SLATE, sx=0.5, sy=1, tx=0.5, ty=0)
for b in (rain, lst, spec):
    cx = b["x"] + b["w"] / 2
    edge(b, panel, SLATE, pts=[(cx, BUS_Y), (pcx, BUS_Y)], sx=0.5, sy=1, tx=0.5, ty=0)

# --- lanes
def lane(y, tint, col, name, titles, note):
    vertex(LX0, y, LX1 - LX0, LANE_H, "",
           BASE + f"rounded=1;arcSize=10;absoluteArcSize=1;fillColor={tint};strokeColor=none;")
    text(LX0 + 16, y + 8, 300, 32,
         f'<span style="font-variant:small-caps;font-weight:bold;font-size:{TS + 2}px;'
         f'color:{col};letter-spacing:0.5px">{name}</span>')
    gap = (LX1 - LX0 - 30 - 3 * BOX_W) / 2
    bs = []
    for k, (t, s) in enumerate(titles):
        bs.append(box(LX0 + 15 + k * (BOX_W + gap), y + 46, BOX_W, BOX_H, t, s, col))
    for a, b in zip(bs, bs[1:]):
        edge(a, b, col, sx=1, sy=0.5, tx=0, ty=0.5)
    text(LX0 + 16, y + 46 + BOX_H + 8, LX1 - LX0 - 32, 30,
         f'<span style="font-size:{BS}px;font-style:italic;color:{col}">{note}</span>')
    return bs


A = lane(A_Y, T_BURG, BURG, "Association",
         [("NB-DLNM", "3-way fixed effects"), ("Nested models", "M0 → M1 → … → M5"),
          ("Holdout", "2024 · 2025")],
         "+ 13 robustness specifications")
P = lane(P_Y, T_TEAL, TEAL, "Prediction",
         [("Forecasts", "1–3 months ahead"), ("Ablation", "± spectral indices"),
          ("Rolling origins", "18 × 1–16 months")],
         "seasonal · ridge · RF · XGBoost · LSTM · Transformer")

# panel -> lanes
for bs, col, lab in ((A, BURG, "lags 0–4"), (P, TEAL, "past only")):
    b = bs[0]
    yc = b["y"] + b["h"] / 2
    edge(panel, b, col, sx=1, sy=(yc - A_Y) / panel["h"], tx=0, ty=0.5, lab=lab, loff=(0, -16))

# --- verdict
V_Y0, V_Y1 = A_Y + 40, P_Y + LANE_H - 40
verdict = vertex(VX0, V_Y0, VX1 - VX0, V_Y1 - V_Y0,
                 label("Verdict", "association<br>→ skill?", "#FFFFFF", "#FFFFFF",
                       ts=TS + 2),
                 BASE + f"rounded=1;arcSize=14;absoluteArcSize=1;fillColor={GREEN};strokeColor={GREEN};"
                        "align=center;verticalAlign=middle;spacing=8;")
for bs, col, lab in ((A, BURG, "vs M0"), (P, TEAL, "vs seasonal")):
    b = bs[2]
    yc = b["y"] + b["h"] / 2
    edge(b, verdict, col, sx=1, sy=0.5, tx=0, ty=(yc - V_Y0) / verdict["h"], lab=lab, loff=(0, -16))

# --- time-split bar (ochre accent)
TB_Y, TB_H = 625, 38
months = [("Train", 18, 1.0), ("Val", 6, 0.75), ("Test", 12, 0.5), ("External", 8, 0.3)]
tot = sum(m for _, m, _ in months)
ppm = (LX1 - LX0) / tot
text(PX0, TB_Y, PX1 - PX0, TB_H,
     f'<span style="font-variant:small-caps;font-weight:bold;font-size:{TS}px;color:{OCHRE}">Data splits</span>',
     align="center")
x = LX0
ticks = ["2023-01"]
tick_lab = ["2023-01", "2024-07", "2025-01", "2026-01", "2026-08"]
xs = [x]
for name, m, op in months:
    w = m * ppm
    fc = OCHRE if op == 1.0 else None
    st = (BASE + f"rounded=0;fillColor={OCHRE};opacity={int(op * 100)};strokeColor=#FFFFFF;strokeWidth=2;"
          "align=center;verticalAlign=middle;")
    vertex(round(x, 1), TB_Y, round(w, 1), TB_H, "", st)
    tcol = "#FFFFFF" if op >= 0.75 else "#5A3A0A"
    text(round(x, 1), TB_Y, round(w, 1), TB_H,
         f'<span style="font-size:{BS}px;font-weight:bold;color:{tcol}">{name}</span>', align="center")
    x += w
    xs.append(x)
for xx, t in zip(xs, tick_lab):
    vertex(round(xx, 1) - 0.75, TB_Y + TB_H, 1.5, 8, "",
           BASE + f"rounded=0;fillColor={OCHRE};strokeColor=none;")
    al = "center"
    text(round(xx - 50, 1), TB_Y + TB_H + 8, 100, 26,
         f'<span style="font-size:{BS}px;color:{INK}">{t}</span>', align=al)

# --- outputs
O_Y, O_H = 800, 84
BUS2 = 755
ow = 270
gap = (VX1 - PX0 - 4 * ow) / 3
outs = []
for k, (t, s) in enumerate([("Rate ratios", "lags 0–4 months"), ("Holdout gain", "over M0"),
                            ("Forecast skill", "WAPE · F1 · ρ"), ("2027 outlook", "top-quartile hotspots")]):
    outs.append(box(PX0 + k * (ow + gap), O_Y, ow, O_H, t, s, GREEN, sw=2))
ocx = outs[-1]["x"] + ow / 2
sxv = (ocx - VX0) / (VX1 - VX0)
for o in outs:
    cx = o["x"] + ow / 2
    pts = [] if o is outs[-1] else [(ocx, BUS2), (cx, BUS2)]
    edge(verdict, o, GREEN, pts=pts, sx=sxv, sy=1, tx=0.5, ty=0)

xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="drawio" version="26.0.0">'
       '<diagram name="Fig2" id="fig2"><mxGraphModel dx="1400" dy="1000" grid="0" gridSize="10" '
       'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" '
       'pageWidth="1300" pageHeight="900" background="#FFFFFF" math="0" shadow="0"><root>'
       '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       '</root></mxGraphModel></diagram></mxfile>')
with open(OUT, "w", encoding="utf-8") as f:
    f.write(xml)
print("cells", len(cells))
