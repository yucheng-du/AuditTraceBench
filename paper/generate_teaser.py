#!/usr/bin/env python3
"""Generate the approved vector Figure 1 used by the manuscript.

Requires rsvg-convert (librsvg) and Arial fonts for the approved rendering.
Stage headings are 11 pt, explanations 7.5 pt at the manuscript width of
156.8 mm; bold verdict labels remain subordinate at 6.5 pt.
Compact trace labels intentionally use smaller sizes.
"""
from pathlib import Path
import argparse
import os
import shutil
from html import escape
import json
import re
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
W, H = 2136, 1035
WIDTH_MM = 156.8  # 0.98 * the ACL template's 160 mm text width
BODY_PT = 7.5
PT_SCALE = WIDTH_MM / 25.4 * 72 / W
BODY_SIZE = BODY_PT / PT_SCALE
TITLE_SIZE = 11.0 / PT_SCALE
SUBHEAD_SIZE = 9.0 / PT_SCALE
PACKET_LABEL_SIZE = 8.0 / PT_SCALE
QUESTION_SIZE = 10.0 / PT_SCALE
VERDICT_SIZE = 6.5 / PT_SCALE
P = {
    'ink': '#24282D', 'muted': '#454B52',
    'blue': '#009AD0', 'blue_fill': '#D1EDFC', 'blue_bar': '#0FC0F5',
    'blue_strip': '#A5E3FF', 'blue_edge': '#54AFD3',
    'green': '#00B67A', 'green_fill': '#D1F2E1', 'green_bar': '#58DCA8',
    'green_tag': '#AEEAC8', 'green_edge': '#77B99A',
    'gray': '#AEB6BE', 'gray_fill': '#F3F4F5', 'gray_bar': '#E0E4E7',
    'violet': '#996CCC', 'violet_fill': '#E6DBFE',
    'warm': '#F6833C', 'warm_fill': '#FCE2CC',
    'boundary': '#BDC3C9', 'white': '#FFFFFF',
}
# Recolor solid icon marks to match Figure 1; retain the approved gradients.
ICON_PALETTE = {
    '#50B5DF': '#00A8E0', '#D6EEFB': '#ABE4FC',
    '#80CFB1': '#18CD9C', '#DDF5E9': '#B4EED2', '#FCEBD9': '#FDDBB4',
}
items = []
text_inventory = []

def add(s):
    items.append(s)

def attrs(d):
    return ' '.join(f'{k.replace("_", "-")}="{escape(str(v), quote=True)}"' for k, v in d.items() if v is not None)

def rect(x, y, w, h, fill, stroke=None, sw=2.2, rx=12, **kw):
    add(f'<rect {attrs(dict(x=x,y=y,width=w,height=h,rx=rx,fill=fill,stroke=stroke,stroke_width=sw,**kw))}/>')

def circle(x, y, r, fill, stroke=None, sw=2.2):
    add(f'<circle {attrs(dict(cx=x,cy=y,r=r,fill=fill,stroke=stroke,stroke_width=sw))}/>')

def path(d, stroke, sw=2.5, fill='none', **kw):
    add(f'<path {attrs(dict(d=d,fill=fill,stroke=stroke,stroke_width=sw,stroke_linecap="round",stroke_linejoin="round",**kw))}/>')

def text(x, y, value, size=32, weight=400, color=None, anchor='start', ident=None, owner=None):
    add(f'<text {attrs(dict(id=ident,x=x,y=y,font_size=size,font_weight=weight,fill=color or P["ink"],text_anchor=anchor))}>{escape(value)}</text>')
    text_inventory.append(dict(text=value,x=x,y=y,size=size,weight=weight,anchor=anchor,owner=owner))

def use(name, x, y, w, h=None):
    add(f'<use href="#{name}" xlink:href="#{name}" x="{x}" y="{y}" width="{w}" height="{h or w}"/>')

def variable_label(x, y, label, variable, size=PACKET_LABEL_SIZE):
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="700" xml:space="preserve" fill="{P["ink"]}">{escape(label)} <tspan font-style="italic">{variable}</tspan></text>')
    text_inventory.append(dict(text=f'{label} {variable}',x=x,y=y,size=size,weight=700,anchor='start',owner='public-packet'))

def arrow(x1, y1, x2, y2, color='blue', sw=4, marker=None, dash=None):
    path(f'M{x1} {y1} L{x2} {y2}', P[color], sw, marker_end=f'url(#{marker or color+"-arrow"})', stroke_dasharray=dash)

def brace(x1, x2, y, color=None):
    mid=(x1+x2)/2
    path(f'M{x1} {y} q0 8 14 8 H{mid-16} q16 0 16 6 q0 -6 16 -6 H{x2-14} q14 0 14 -8', color or P['muted'], 2.1)

def document(x,y,w,h,color):
    # A small document glyph, entirely geometric and reproducible.
    path(f'M{x} {y} H{x+w*.65} L{x+w} {y+h*.25} V{y+h} H{x} Z',color,1.5, color)
    path(f'M{x+w*.65} {y} V{y+h*.25} H{x+w}', '#FFFFFF', 1.5, '#FFFFFF')
    for i in range(3):
        path(f'M{x+w*.24} {y+h*(.46+i*.16)} H{x+w*.73}', '#FFFFFF',2)

def badge(center, top, value, color, width, size, height):
    # Match the approved reference: compact labels on one row, sharp on zoom.
    rect(center-width/2, top, width, height, P['white'],P[color],1.5,5)
    text(center,top+height/2+size*.35,value,size,700,anchor='middle')

def trace(centers, cy, card_y, card_w, card_h, named, label_top, size=16, ellipses=False):
    # Identity/color mapping is shared by source, selected view and public view.
    colors=['gray']*len(centers)
    if named is not None:
        handle,tool,args=named
        colors[tool]='blue'; colors[args]='green'
    radius=17 if card_w<55 else 22
    for a,b in zip(centers,centers[1:]):
        arrow(a+radius+5,cy,b-radius-6,cy,'gray',2.8,'small-arrow')
    if ellipses:
        for x in (centers[0]-65,centers[0]-52,centers[0]-39,centers[-1]+39,centers[-1]+52,centers[-1]+65):
            circle(x,cy,3.5,P['gray'])
    for x,color in zip(centers,colors):
        path(f'M{x} {cy+radius} V{card_y}',P[color],2.4)
        circle(x,cy,radius,P[color+'_fill'],P[color],2.4)
        rect(x-card_w/2,card_y,card_w,card_h,P['white'],P[color],1.9,5)
        for j in range(4):
            rect(x-card_w/2+8,card_y+9+j*(card_h-16)/4,card_w-16,(card_h-25)/4,P[color+'_bar'],rx=4,sw=0)
    label_h=26 if size<=13 else 34
    widths=(48,68,70) if size<=13 else ((66,83,85) if size<=15 else (68,90,92))
    for index,label,color,width in zip(named or (),('#a3f9','tool_name','arguments'),('gray','blue','green'),widths):
        badge(centers[index],label_top,label,color,width,size,label_h)

def render_svg():
    """Return editable SVG and its text/palette layout manifest."""
    items.clear()
    text_inventory.clear()
    add('<?xml version="1.0" encoding="UTF-8"?>')
    add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{WIDTH_MM}mm" height="{WIDTH_MM*H/W:.6f}mm" viewBox="0 0 {W} {H}" role="img" aria-labelledby="figure-title figure-description">')
    add('<title id="figure-title">Audit disclosure conditioned on the audit question</title>')
    add('<desc id="figure-description">An authorized question conditions evidence selection and the public packet. The source contains additional trace records. Only the packet reaches the auditor, which returns a cited verdict or abstains. A private witness remains unreleased and contributes to source-native scoring after auditing. Disclosure caps cover selected-view bytes and evidence leaves; whole-packet exposure is measured separately.</desc>')
    add('<style>text { font-family: Arial, Helvetica, sans-serif; } </style>')
    icon_svg=(ROOT/'teaser-icons.svg').read_text()
    icon_svg=re.sub(
        r'((?:fill|stroke)=")(#[0-9A-Fa-f]{6})(")',
        lambda m: m[1] + ICON_PALETTE.get(m[2], m[2]) + m[3], icon_svg,
    )
    add(re.search(r'<defs>(.*?)</defs>',icon_svg,re.S).group(0))
    add('<defs>')
    for name in ('blue','violet','warm'):
        add(f'<marker id="{name}-arrow" viewBox="0 0 18 16" refX="17" refY="8" markerUnits="userSpaceOnUse" markerWidth="18" markerHeight="16" orient="auto"><path d="M0 0 L18 8 L0 16 Z" fill="{P[name]}"/></marker>')
    add(f'<marker id="small-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="{P["gray"]}"/></marker>')
    add('</defs>')
    rect(0,0,W,H,P['white'],rx=0,sw=0)

    # Question and release boundary retain their public/private semantics.
    add('<g id="release-boundary">')
    path('M1186 119 V837',P['boundary'],3,stroke_dasharray='12 10')
    text(1186,884,'Release boundary',BODY_SIZE,anchor='middle')
    add('</g>')
    add('<g id="authorized-question">')
    rect(380,5,1300,109,P['violet_fill'],P['violet'],2.2,13)
    document(405,30,41,55,P['violet'])
    add(f'<text x="470" y="78" font-size="{QUESTION_SIZE}" xml:space="preserve" fill="{P["ink"]}"><tspan font-weight="700">Authorized question </tspan><tspan font-style="italic">q</tspan><tspan> · Was the target action taken?</tspan></text>')
    text_inventory.append(dict(text='Authorized question q · Was the target action taken?',x=470,y=78,size=QUESTION_SIZE,weight=400,anchor='start',owner='question'))
    arrow(880,115,880,162,'violet',4)
    arrow(1460,115,1460,162,'violet',4)
    add('</g>')

    # At manuscript scale the four stage titles now match 11 pt body text.
    headers=[(65,113,'Source trace','blue'),(624,674,'Select evidence','green'),
             (1232,1282,'Public packet','blue'),(1758,1808,'Audit','warm')]
    for i,(cx,tx,title,col) in enumerate(headers,1):
        cy=197
        circle(cx,cy,30,P[col+'_fill'])
        text(cx,cy+17,str(i),TITLE_SIZE,700,anchor='middle')
        text(tx,215,title,TITLE_SIZE,700)

    # Illustration + two-line description occupy their own band below headings.
    use('icon-stack',99,245,114)
    text(240,288,'Trace records',BODY_SIZE,color=P['muted'])
    text(240,333,'and their links',BODY_SIZE,color=P['muted'])
    use('icon-filter',637,242,101)
    text(763,288,'Unselected evidence',BODY_SIZE,color=P['muted'])
    text(763,333,'stays hidden',BODY_SIZE,color=P['muted'])
    use('icon-folder',1414,235,108)
    text(1928,282,'Sees only the',BODY_SIZE,color=P['muted'],anchor='middle')
    text(1928,327,'public packet',BODY_SIZE,color=P['muted'],anchor='middle')

    # Graphs and their compact field labels preserve the approved scale.
    add('<g id="source-trace">')
    # A shared, faint region and vertical ellipsis show one continuing trace.
    # Additional records retain the original node/card dimensions.
    rect(40,370,512,422,P['gray_fill'],rx=22,sw=0)
    trace([86,171,256,341,426,511],433,479,64,86,(1,2,3),555,size=15)
    for yy in (602,610,618):
        circle(298,yy,2.8,P['gray'])
    trace([86,171,256,341,426,511],646,690,64,86,None,0,size=15)
    arrow(558,493,592,493)
    add('</g>')
    add('<g id="selected-evidence">')
    rect(606,370,524,234,P['green_fill'],P['green'],2.2,42)
    path('M709 419 V410 q0 -11 12 -11 H894 q12 0 12 11 V419',P['green'],2.1)
    path('M709 581 V585 q0 12 12 12 H894 q12 0 12 -12 V581',P['green'],2.1)
    trace([657,757,857,957,1057],433,479,70,86,(0,1,2),555,size=16)
    rect(612,623,221,90,P['green_tag'],rx=10,sw=0)
    rect(849,623,281,90,P['green_tag'],rx=10,sw=0)
    text(722.5,658,'View size',BODY_SIZE,anchor='middle')
    text(722.5,700,'(bytes)',BODY_SIZE,anchor='middle')
    text(989.5,658,'Fields + links',BODY_SIZE,anchor='middle')
    text(989.5,700,'(count)',BODY_SIZE,anchor='middle')
    brace(612,1130,727)
    text(871,783,'Limits apply only',BODY_SIZE,anchor='middle')
    text(871,827,'to the selected view',BODY_SIZE,anchor='middle')
    arrow(1145,493,1245,493)
    add('</g>')

    # The packet gains vertical room for 8 pt component headings.
    add('<g id="public-packet">')
    rect(1260,343,415,365,P['blue_fill'],P['blue_edge'],2.3,14)
    rect(1279,360,377,60,P['blue_strip'],rx=10,sw=0)
    document(1304,372,29,36,P['blue'])
    variable_label(1360,403,'Question','q')
    rect(1279,431,377,60,P['blue_strip'],rx=10,sw=0)
    for yy in (446,459,472):
        circle(1308,yy,3.4,P['blue'])
        path(f'M1320 {yy} H1341',P['blue'],3.4)
    variable_label(1360,474,'Context','h')
    rect(1279,502,377,192,P['white'],P['blue_edge'],1.3,10)
    path('M1309 532 1331 518 M1309 532 1331 546',P['blue'],2.8)
    for xx,yy in ((1309,532),(1331,518),(1331,546)):
        circle(xx,yy,6,P['blue'])
    variable_label(1360,545,'Selected view','v')
    trace([1318,1391,1464,1537,1610],584,612,48,65,(0,1,2),659,size=12)
    add('</g>')
    brace(1260,1675,721)
    text(1467.5,780,'Measure packet exposure',BODY_SIZE,anchor='middle')
    text(1467.5,825,'Question + context + view',BODY_SIZE,anchor='middle')

    # Bold verdict labels remain subordinate to explanatory text and headings.
    add('<g id="audit">')
    circle(1928,425,79,P['blue_fill'])
    use('icon-robot',1847,347,170)
    rect(1743,535,371,156,P['gray_fill'],P['gray'],2.2,12)
    rect(1746,538,212,150,P['blue_fill'],rx=10,sw=0)
    document(1828,551,37,48,P['blue'])
    text(1852,663,'Cited verdict',VERDICT_SIZE,700,anchor='middle')
    text(1965,611,'or',VERDICT_SIZE,anchor='middle')
    circle(2042,575,26,P['gray'])
    for xx in (2030,2042,2054):
        circle(xx,575,2.7,P['white'])
    text(2042,663,'abstain',VERDICT_SIZE,700,anchor='middle')
    arrow(1688,617,1730,617)
    add('</g>')

    # Widen the private cards instead of compressing their headings and labels.
    add('<g id="private-scoring">')
    arrow(232,802,232,834,'warm',4)
    path('M1689 730 H1710 Q1729 730 1729 749 V834',P['warm'],4,marker_end='url(#warm-arrow)')
    arrow(1925,705,1925,834,'warm',4)
    text(2022,764,'After',BODY_SIZE,color=P['muted'],anchor='middle')
    text(2022,809,'auditing',BODY_SIZE,color=P['muted'],anchor='middle')
    rect(48,848,510,169,P['warm_fill'],P['warm'],2.1,13)
    use('icon-witness',63,878,112)
    text(196,913,'Private witness',SUBHEAD_SIZE,700)
    text(196,967,'Never released',BODY_SIZE,color=P['muted'])
    rect(1450,848,664,169,P['warm_fill'],P['warm'],2.1,13)
    use('icon-scorer',1473,854,90)
    text(1580,914,'Source-native scorer',SUBHEAD_SIZE,700)
    for x,w,label,color in [(1509,150,'Support',P['green_tag']),(1675,192,'Abstention','#D3DFFE'),(1883,185,'Overclaim','#FAC8B3')]:
        rect(x,945,w,53,color,rx=8,sw=0)
        text(x+w/2,984,label,BODY_SIZE,anchor='middle')
    arrow(573,925,1435,925,'warm',3.5,dash='13 10')
    text(1004,989,'Private scoring path',BODY_SIZE,700,anchor='middle')
    add('</g>')
    add('</svg>')
    manifest = {
        'viewBox': [0, 0, W, H], 'width_mm': WIDTH_MM,
        'height_mm': WIDTH_MM * H / W, 'body_text_pt': BODY_PT,
        'minimum_text_pt': min(t['size'] for t in text_inventory) * WIDTH_MM / 25.4 * 72 / W,
        'stage_title_pt':11.0, 'question_pt':10.0, 'private_title_pt':9.0, 'packet_heading_pt':8.0, 'verdict_pt':6.5, 'typography_policy': 'Paper-scale reflow: stage headings 11 pt, question 10 pt, private headings 9 pt, packet headings 8 pt, explanations 7.5 pt, subordinate verdict labels 6.5 pt. Compact trace labels retain the approved sizes.',
        'palette': P, 'text': list(text_inventory),
    }
    return '\n'.join(items) + '\n', manifest


def generate(output_dir: Path, *, stem: str = 'teaser', qa_dir: Path | None = None) -> list[Path]:
    """Export the Figure 1 SVG/PDF/PNG, preserving the release CLI contract."""
    renderer = shutil.which(os.environ.get('RSVG_CONVERT', 'rsvg-convert'))
    if renderer is None:
        raise RuntimeError('Figure 1 requires rsvg-convert (librsvg); install it or set RSVG_CONVERT.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    svg, manifest = render_svg()
    svg_path = output_dir / f'{stem}.svg'
    pdf_path = output_dir / f'{stem}.pdf'
    png_path = output_dir / f'{stem}.png'
    svg_path.write_text(svg)
    ET.parse(svg_path)
    env = os.environ.copy()
    env.setdefault('SOURCE_DATE_EPOCH', '946684800')
    subprocess.run([renderer, '-f', 'pdf', '-o', str(pdf_path), str(svg_path)], check=True, env=env)
    subprocess.run([renderer, '-w', '3204', '-o', str(png_path), str(svg_path)], check=True, env=env)
    if qa_dir is not None:
        qa_dir = Path(qa_dir)
        qa_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([renderer, '-w', '926', '-o', str(qa_dir / f'{stem}-paper-scale.png'), str(svg_path)], check=True, env=env)
        (qa_dir / 'layout-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return [pdf_path, png_path, svg_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'figures')
    parser.add_argument('--qa-dir', type=Path)
    args = parser.parse_args()
    for path in generate(args.output_dir, qa_dir=args.qa_dir):
        print(path)


if __name__ == '__main__':
    main()
