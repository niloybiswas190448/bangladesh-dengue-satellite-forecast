import os
"""Fig. 2 analytical framework (conceptual model + analytical sequence), written as draw.io XML.
Usage: python make_fig2_v3.py OUT.drawio"""
import sys
from xml.sax.saxutils import escape

OUT = sys.argv[1]
BURG, GREEN, SLATE, OCHRE, TXT = '#8B2F3C', '#2E6B4F', '#4A5A6A', '#B7791F', '#1F1F1F'
FONT = 'Cambria'
cells, n = [], [1]


def nid():
    n[0] += 1
    return f'c{n[0]}'


def box(x, y, w, h, html, stroke, sw=1.4, dashed=False, fill='#FFFFFF', fs=15, align='center', valign='middle', rounded=1):
    i = nid()
    st = (f'rounded={rounded};arcSize=4;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};'
          f'fontFamily={FONT};fontSize={fs};fontColor={TXT};align={align};verticalAlign={valign};spacing=4;'
          + ('dashed=1;dashPattern=6 4;' if dashed else ''))
    cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return dict(id=i, x=x, y=y, w=w, h=h)


def text(x, y, w, h, html, fs=15, align='center', color=TXT):
    i = nid()
    st = (f'text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;fontFamily={FONT};fontSize={fs};'
          f'fontColor={color};align={align};verticalAlign=middle;')
    cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def edge(pts, color, sw=1.4, dashed=False, start=False, end=True, label=None, lx=0, ly=0, lfs=14):
    """Polyline through absolute points; arrowheads as requested."""
    i = nid()
    st = (f'html=1;endArrow={"block" if end else "none"};endFill=1;endSize=7;'
          f'startArrow={"block" if start else "none"};startFill=1;startSize=7;'
          f'strokeColor={color};strokeWidth={sw};rounded=0;' + ('dashed=1;dashPattern=6 4;' if dashed else ''))
    (sx, sy), (tx, ty) = pts[0], pts[-1]
    mids = ''.join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
    cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                 f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
                 + (f'<Array as="points">{mids}</Array>' if mids else '') + '</mxGeometry></mxCell>')
    if label:
        text(lx, ly, 230, 22, f'<i>{label}</i>', fs=lfs, align='left', color=color)


def titled(title, lines, color):
    return (f'<div style="font-weight:bold;letter-spacing:0.3px;border-bottom:1px solid {color};'
            f'margin:0 14px 3px 14px;padding-bottom:2px;font-size:16px">{title}</div>'
            + '<br>'.join(lines))


# ---------------- conceptual model
L = box(10, 22, 150, 324, '<b style="font-size:16px">DISTRICT, SEASON<br>AND TREND</b><br><br>District<br>Calendar month<br>Year'
        '<br><br><span style="font-size:14px">(fixed effects)</span>', SLATE, sw=1.6)
X0, BW, BH = 210, 250, 96
A = box(X0, 22, BW, BH, titled('A. CLIMATE', ['Rainfall (CHIRPS)', 'Land surface temperature (MODIS)'], BURG), BURG, sw=1.6, valign='top')
B = box(X0, 136, BW, BH, titled('B. SPECTRAL INDICES', ['Vegetation (NDVI)', 'Surface water (NDWI)', 'Built-up (NDBI)'], BURG), BURG, sw=1.6, valign='top')
C = box(X0, 250, BW, BH, titled('C. DENGUE HISTORY', ['Lagged admissions', 'Same month, previous year', 'Population density'], SLATE), SLATE, sw=1.6, valign='top')
for bx in (A, B, C):
    cy = bx['y'] + bx['h'] / 2
    edge([(160, cy), (X0, cy)], SLATE, sw=1.4, dashed=True)
edge([(X0 + BW / 2, 118), (X0 + BW / 2, 136)], BURG, sw=1.2, start=True)
edge([(X0 + BW / 2, 232), (X0 + BW / 2, 250)], SLATE, sw=1.2, start=True)

AS = box(520, 136, 150, BH, '<b style="font-size:16px">LAGGED<br>ASSOCIATION</b><br>rate ratios,<br>lags 0–4 months', GREEN, sw=1.6)
SK = box(752, 136, 138, BH, '<b style="font-size:16px">FORECAST<br>SKILL</b><br>on held-out<br>periods', GREEN, sw=3.2)
ax = AS['x'] + AS['w'] / 2
edge([(X0 + BW, 70), (ax, 70), (ax, 136)], BURG, sw=1.6)
edge([(X0 + BW, 184), (520, 184)], BURG, sw=1.6)
edge([(670, 184), (752, 184)], GREEN, sw=3.2)
text(670, 142, 82, 40, '<i>does it<br>translate?</i>', fs=14, color=GREEN)
sx = SK['x'] + SK['w'] / 2
edge([(X0 + BW, 298), (sx, 298), (sx, 232)], SLATE, sw=2.4)
text(470, 274, 260, 22, '<i>benchmark: seasonal baselines</i>', fs=14, align='left', color=SLATE)
text(470, 46, 200, 22, '<i>lagged exposures</i>', fs=14, align='left', color=BURG)

# ---------------- analytical sequence
cells.append(f'<mxCell id="{nid()}" style="html=1;endArrow=none;strokeColor=#C8C8C8;strokeWidth=1.2;" edge="1" parent="1">'
             '<mxGeometry relative="1" as="geometry"><mxPoint x="10" y="362" as="sourcePoint"/>'
             '<mxPoint x="890" y="362" as="targetPoint"/></mxGeometry></mxCell>')
text(10, 370, 300, 24, f'<b style="letter-spacing:0.6px">ANALYTICAL SEQUENCE</b>', fs=14, align='left', color=SLATE)
SW, GAP, SY, SH = 160, 20, 400, 60
labels = [('Exploratory analysis<br>and screening', SLATE, 1.4), ('Distributed-lag<br>NB panel models', BURG, 2.6),
          ('Chronological<br>holdout (2024, 2025)', BURG, 2.6), ('Forecasting and<br>spectral-index ablation', BURG, 2.6),
          ('Rolling origins and<br>2027 outlook', SLATE, 1.4)]
seq = []
for k, (t, col, sw) in enumerate(labels):
    seq.append(box(10 + k * (SW + GAP), SY, SW, SH, f'<b>{t}</b>', col, sw=sw, fs=14))
for a, b in zip(seq[:-1], seq[1:]):
    edge([(a['x'] + SW, SY + SH / 2), (b['x'], SY + SH / 2)], SLATE, sw=1.4)

# sequential model entry
SB = box(95, 498, 710, 92, '', OCHRE, sw=1.4, dashed=True, rounded=1)
text(95, 502, 710, 22, f'<b>Sequential model entry</b>', fs=14, color=OCHRE)
dx = seq[1]['x'] + SW / 2
edge([(dx, SY + SH), (dx, 498)], OCHRE, sw=1.4, dashed=True)
mw, mg, my, mh = 150, 24, 528, 52
ms = [('Fixed effects only<br>(M0)', SLATE, 1.4), ('+ Rainfall, LST<br>(M1)', BURG, 1.4), ('+ NDVI, NDWI<br>(M2–M4)', BURG, 1.4),
      ('+ Non-linear<br>exposure (M5)', BURG, 2.6)]
x = 95 + (710 - (4 * mw + 3 * mg)) / 2
mb = []
for t, col, sw in ms:
    mb.append(box(x, my, mw, mh, f'<b>{t}</b>' if sw > 2 else t, col, sw=sw, fs=14)); x += mw + mg
for a, b in zip(mb[:-1], mb[1:]):
    edge([(a['x'] + mw, my + mh / 2), (b['x'], my + mh / 2)], SLATE, sw=1.4)
text(60, 596, 780, 22, '<i>A block counts as useful for early warning only if it improves prediction on held-out years beyond M0 and seasonal baselines</i>',
     fs=14, color=TXT)

# ---------------- legend
ly = 640
edge([(40, ly), (100, ly)], BURG, sw=1.6); text(108, ly - 11, 180, 22, 'Lagged association', fs=14, align='left')
edge([(300, ly), (360, ly)], GREEN, sw=3.2); text(368, ly - 11, 180, 22, 'Predictive test', fs=14, align='left')
edge([(540, ly), (600, ly)], SLATE, sw=1.4, dashed=True); text(608, ly - 11, 260, 22, 'Adjustment / analytical link', fs=14, align='left')

xml = ('<mxfile host="drawio"><diagram name="Fig2" id="fig2"><mxGraphModel dx="900" dy="660" grid="0" gridSize="10" '
       'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="900" pageHeight="660" '
       'background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + ''.join(cells) + '</root></mxGraphModel></diagram></mxfile>')
open(OUT, 'w', encoding='utf-8').write(xml)
print('wrote', OUT, len(cells), 'cells')
