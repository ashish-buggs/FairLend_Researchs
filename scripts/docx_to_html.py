#!/usr/bin/env python3
"""
Exact OOXML (.docx) -> Print-Ready A4 HTML Converter for FairLend Research Dissertation.
Reads word/document.xml, word/_rels/document.xml.rels, and word/media/* directly from
public/FairLend_Research_Dissertation_Final.docx so the exported PDF matches the DOCX
word-for-word, table-for-table, diagram-for-diagram, and screenshot-for-screenshot.
"""

import base64
import html
import os
import sys
import zipfile
import xml.etree.ElementTree as ET

NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
}

W = f"{{{NS['w']}}}"
R = f"{{{NS['r']}}}"


def dxa_to_pt(val, default=0.0):
    if val is None:
        return default
    try:
        return int(val) / 20.0
    except ValueError:
        return default


def emu_to_pt(val, default=0.0):
    if val is None:
        return default
    try:
        return int(val) / 12700.0
    except ValueError:
        return default


def parse_color(val):
    if not val or val.lower() in ('auto', 'none'):
        return None
    val = val.lstrip('#')
    if len(val) == 6:
        return f"#{val}"
    return None


def border_css(el):
    if el is None:
        return None
    val = el.get(f"{W}val", "none")
    if val in ("none", "nil"):
        return "none"
    sz = el.get(f"{W}sz")
    # w:sz is in eighths of a point
    width_pt = max(0.5, int(sz) / 8.0) if sz and sz.isdigit() else 0.75
    color = parse_color(el.get(f"{W}color")) or "#CBD5E1"
    style = "dashed" if "dash" in val else ("dotted" if "dot" in val else "solid")
    return f"{width_pt:.2f}pt {style} {color}"


def render_paragraph(p, rel_media, in_table=False):
    pPr = p.find('w:pPr', NS)
    styles = []
    classes = []
    has_page_break_before = False
    has_sect_break = False

    if pPr is not None:
        if pPr.find('w:pageBreakBefore', NS) is not None:
            has_page_break_before = True
        if pPr.find('w:sectPr', NS) is not None:
            has_sect_break = True

        jc = pPr.find('w:jc', NS)
        if jc is not None:
            align = jc.get(f"{W}val")
            if align == 'both':
                styles.append("text-align: justify;")
            elif align in ('left', 'center', 'right'):
                styles.append(f"text-align: {align};")

        sp = pPr.find('w:spacing', NS)
        if sp is not None:
            before = sp.get(f"{W}before")
            after = sp.get(f"{W}after")
            line = sp.get(f"{W}line")
            if before is not None:
                styles.append(f"margin-top: {dxa_to_pt(before):.1f}pt;")
            if after is not None:
                styles.append(f"margin-bottom: {dxa_to_pt(after):.1f}pt;")
            if line is not None:
                mult = int(line) / 240.0
                # Slightly calibrate HTML line-height to closely match Word's 1.5 spacing
                styles.append(f"line-height: {max(1.08, mult * 0.96):.2f};")

        ind = pPr.find('w:ind', NS)
        if ind is not None:
            left = ind.get(f"{W}left")
            right = ind.get(f"{W}right")
            first = ind.get(f"{W}firstLine")
            if left:
                styles.append(f"padding-left: {dxa_to_pt(left):.1f}pt;")
            if right:
                styles.append(f"padding-right: {dxa_to_pt(right):.1f}pt;")
            if first:
                styles.append(f"text-indent: {dxa_to_pt(first):.1f}pt;")

        shd = pPr.find('w:shd', NS)
        if shd is not None:
            fill = parse_color(shd.get(f"{W}fill"))
            if fill:
                styles.append(f"background-color: {fill};")
                if not in_table:
                    styles.append("padding: 6pt 9pt;")

        pBdr = pPr.find('w:pBdr', NS)
        if pBdr is not None:
            for side in ('top', 'bottom', 'left', 'right'):
                b = border_css(pBdr.find(f'w:{side}', NS))
                if b and b != 'none':
                    styles.append(f"border-{side}: {b};")
                    if side == 'bottom' and not in_table:
                        styles.append("padding-bottom: 4pt;")
                    elif side == 'left' and not in_table:
                        styles.append("padding-left: 8pt;")

        if pPr.find('w:keepNext', NS) is not None:
            styles.append("break-after: avoid; page-break-after: avoid;")
        if pPr.find('w:keepLines', NS) is not None:
            styles.append("break-inside: avoid; page-break-inside: avoid;")

    # Check if paragraph contains ONLY a page break
    inline_parts = []
    contains_only_pb = True
    trailing_pb = False
    has_image = False

    for child in p:
        ctag = child.tag.split('}')[-1]
        if ctag == 'r':
            rPr = child.find('w:rPr', NS)
            r_styles = []
            if rPr is not None:
                b_el = rPr.find('w:b', NS)
                if b_el is not None and b_el.get(f"{W}val") != '0':
                    r_styles.append("font-weight: 700;")
                i_el = rPr.find('w:i', NS)
                if i_el is not None and i_el.get(f"{W}val") != '0':
                    r_styles.append("font-style: italic;")
                u_el = rPr.find('w:u', NS)
                if u_el is not None and u_el.get(f"{W}val") != 'none':
                    r_styles.append("text-decoration: underline;")
                c_el = rPr.find('w:color', NS)
                if c_el is not None:
                    col = parse_color(c_el.get(f"{W}val"))
                    if col:
                        r_styles.append(f"color: {col};")
                sz_el = rPr.find('w:sz', NS)
                if sz_el is not None and sz_el.get(f"{W}val"):
                    pt = int(sz_el.get(f"{W}val")) / 2.0
                    r_styles.append(f"font-size: {pt:.1f}pt;")
                rf_el = rPr.find('w:rFonts', NS)
                if rf_el is not None:
                    fn = (rf_el.get(f"{W}ascii") or '').strip()
                    if any(k in fn.lower() for k in ('courier', 'consolas', 'mono')):
                        r_styles.append("font-family: 'Liberation Mono', 'Courier New', monospace;")
                    elif fn:
                        r_styles.append("font-family: 'Liberation Serif', 'Times New Roman', Georgia, serif;")

            run_html = []
            for rchild in child:
                rtag = rchild.tag.split('}')[-1]
                if rtag == 't':
                    txt = rchild.text or ''
                    if txt:
                        contains_only_pb = False
                        run_html.append(html.escape(txt).replace('  ', '&nbsp; '))
                elif rtag == 'tab':
                    contains_only_pb = False
                    run_html.append('&emsp;&emsp;')
                elif rtag == 'br':
                    if rchild.get(f"{W}type") == 'page':
                        trailing_pb = True
                    else:
                        contains_only_pb = False
                        run_html.append('<br/>')
                elif rtag == 'drawing':
                    contains_only_pb = False
                    has_image = True
                    blip = rchild.find('.//a:blip', NS)
                    ext = rchild.find('.//wp:extent', NS)
                    if blip is not None:
                        rid = blip.get(f"{R}embed")
                        if rid and rid in rel_media:
                            w_pt = emu_to_pt(ext.get('cx')) if ext is not None else 440.0
                            h_pt = emu_to_pt(ext.get('cy')) if ext is not None else 280.0
                            # Ensure images fit cleanly within A4 printable width (~465pt)
                            if w_pt > 462.0:
                                scale = 462.0 / w_pt
                                w_pt *= scale
                                h_pt *= scale
                            run_html.append(
                                f'<img src="{rel_media[rid]}" '
                                f'style="width:{w_pt:.1f}pt;height:{h_pt:.1f}pt;max-width:100%;object-fit:contain;display:inline-block;border:0.6pt solid #CBD5E1;border-radius:2pt;" />'
                            )
            if run_html:
                inner = ''.join(run_html)
                if r_styles:
                    inline_parts.append(f'<span style="{"".join(r_styles)}">{inner}</span>')
                else:
                    inline_parts.append(inner)

    out = []
    if has_page_break_before:
        out.append('<div class="page-break"></div>')

    if contains_only_pb and trailing_pb:
        out.append('<div class="page-break"></div>')
    else:
        content = ''.join(inline_parts)
        if not content.strip():
            content = '&nbsp;'
        if has_image:
            classes.append('fig-para')
            styles.append('break-inside: avoid; page-break-inside: avoid; line-height: 1.0;')
        cls_attr = f' class="{" ".join(classes)}"' if classes else ''
        style_attr = f' style="{" ".join(styles)}"' if styles else ''
        out.append(f'<p{cls_attr}{style_attr}>{content}</p>')
        if trailing_pb:
            out.append('<div class="page-break"></div>')

    if has_sect_break:
        out.append('<div class="page-break"></div>')

    return '\n'.join(out)


def render_table(tbl, rel_media):
    tblPr = tbl.find('w:tblPr', NS)
    tblGrid = tbl.find('w:tblGrid', NS)
    grid_cols = []
    if tblGrid is not None:
        for gc in tblGrid.findall('w:gridCol', NS):
            w_val = gc.get(f"{W}w")
            if w_val and w_val.isdigit():
                grid_cols.append(int(w_val))
    total_grid = sum(grid_cols) if grid_cols else 9000

    # Default cell padding from tblCellMar
    def_pad = {'top': 3.5, 'bottom': 3.5, 'left': 5.0, 'right': 5.0}
    tbl_borders = {}
    if tblPr is not None:
        cm = tblPr.find('w:tblCellMar', NS)
        if cm is not None:
            for side in ('top', 'bottom', 'left', 'right'):
                el = cm.find(f'w:{side}', NS)
                if el is not None and el.get(f"{W}w"):
                    def_pad[side] = dxa_to_pt(el.get(f"{W}w"), def_pad[side])
        tb = tblPr.find('w:tblBorders', NS)
        if tb is not None:
            for side in ('top', 'bottom', 'left', 'right', 'insideH', 'insideV'):
                b = border_css(tb.find(f'w:{side}', NS))
                if b:
                    tbl_borders[side] = b

    # Detect if this is a single-cell dark code listing block
    trs = tbl.findall('w:tr', NS)
    is_code_block = False
    if len(trs) == 1:
        tcs0 = trs[0].findall('w:tc', NS)
        if len(tcs0) == 1:
            shd0 = tcs0[0].find('.//w:tcPr/w:shd', NS)
            if shd0 is not None and (shd0.get(f"{W}fill") or '').upper() in ('0F172A', '1E293B', '111827'):
                is_code_block = True

    table_cls = 'doc-table code-table' if is_code_block else 'doc-table'
    colgroup = ''
    if grid_cols and total_grid > 0:
        cols = ''.join(f'<col style="width:{(w / total_grid) * 100:.2f}%;" />' for w in grid_cols)
        colgroup = f'<colgroup>{cols}</colgroup>'

    rows_html = []
    for r_idx, tr in enumerate(trs):
        trPr = tr.find('w:trPr', NS)
        is_header = trPr is not None and trPr.find('w:tblHeader', NS) is not None
        cells_html = []
        for tc in tr.findall('w:tc', NS):
            tcPr = tc.find('w:tcPr', NS)
            c_styles = []
            colspan = 1
            pad = dict(def_pad)

            # Apply table default borders first
            if tbl_borders.get('insideH') == 'none' and tbl_borders.get('top') == 'none':
                c_styles.append('border: none;')
            else:
                b_def = tbl_borders.get('insideH') or tbl_borders.get('top') or '0.5pt solid #CBD5E1'
                c_styles.append(f'border: {b_def};')

            if tcPr is not None:
                gs = tcPr.find('w:gridSpan', NS)
                if gs is not None and gs.get(f"{W}val"):
                    colspan = int(gs.get(f"{W}val"))
                shd = tcPr.find('w:shd', NS)
                if shd is not None:
                    fill = parse_color(shd.get(f"{W}fill"))
                    if fill:
                        c_styles.append(f'background-color: {fill};')
                va = tcPr.find('w:vAlign', NS)
                if va is not None:
                    v = va.get(f"{W}val")
                    if v == 'center':
                        c_styles.append('vertical-align: middle;')
                    elif v == 'bottom':
                        c_styles.append('vertical-align: bottom;')
                tcB = tcPr.find('w:tcBorders', NS)
                if tcB is not None:
                    for side in ('top', 'bottom', 'left', 'right'):
                        b = border_css(tcB.find(f'w:{side}', NS))
                        if b:
                            c_styles.append(f'border-{side}: {b};')
                tcM = tcPr.find('w:tcMar', NS)
                if tcM is not None:
                    for side in ('top', 'bottom', 'left', 'right'):
                        el = tcM.find(f'w:{side}', NS)
                        if el is not None and el.get(f"{W}w"):
                            pad[side] = dxa_to_pt(el.get(f"{W}w"), pad[side])

            c_styles.append(
                f"padding: {pad['top']:.1f}pt {pad['right']:.1f}pt {pad['bottom']:.1f}pt {pad['left']:.1f}pt;"
            )
            inner_blocks = []
            for p in tc.findall('w:p', NS):
                inner_blocks.append(render_paragraph(p, rel_media, in_table=True))

            tag = 'th' if is_header else 'td'
            cs_attr = f' colspan="{colspan}"' if colspan > 1 else ''
            cells_html.append(f'<{tag}{cs_attr} style="{" ".join(c_styles)}">{"".join(inner_blocks)}</{tag}>')

        row_html = f'<tr>{"".join(cells_html)}</tr>'
        if is_header and r_idx == 0:
            rows_html.append(f'<thead>{row_html}</thead><tbody>')
        else:
            rows_html.append(row_html)

    if any(r.startswith('<thead>') for r in rows_html):
        rows_html.append('</tbody>')

    return f'<table class="{table_cls}">{colgroup}{"".join(rows_html)}</table>'


def convert(docx_path, out_html_path):
    with zipfile.ZipFile(docx_path, 'r') as z:
        doc_xml = z.read('word/document.xml')
        rels_xml = z.read('word/_rels/document.xml.rels')

        # Build rId -> data URI map
        rel_media = {}
        rels_root = ET.fromstring(rels_xml)
        for rel in rels_root.findall('rel:Relationship', NS):
            rid = rel.get('Id')
            target = rel.get('Target', '')
            if target.startswith('media/'):
                full = f'word/{target}'
                if full in z.namelist():
                    ext = os.path.splitext(target)[1].lower().lstrip('.') or 'png'
                    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
                    b64 = base64.b64encode(z.read(full)).decode('ascii')
                    rel_media[rid] = f'data:{mime};base64,{b64}'

    root = ET.fromstring(doc_xml)
    body = root.find('w:body', NS)

    blocks = []
    for el in body:
        tag = el.tag.split('}')[-1]
        if tag == 'p':
            blocks.append(render_paragraph(el, rel_media, in_table=False))
        elif tag == 'tbl':
            blocks.append(render_table(el, rel_media))

    body_html = '\n'.join(blocks)
    # Collapse accidental double consecutive page breaks
    while '<div class="page-break"></div>\n<div class="page-break"></div>' in body_html:
        body_html = body_html.replace(
            '<div class="page-break"></div>\n<div class="page-break"></div>',
            '<div class="page-break"></div>',
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>FairLend Research Dissertation — Final</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 21mm 19mm 22mm 22mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #111827;
    font-family: 'Liberation Serif', 'Times New Roman', Georgia, serif;
    font-size: 12pt;
    line-height: 1.45;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  p {{
    margin: 0 0 6pt 0;
    orphans: 3;
    widows: 3;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
    height: 0;
    margin: 0;
    padding: 0;
  }}
  .fig-para {{
    text-align: center;
    margin: 6pt 0 4pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .doc-table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    margin: 5pt 0 9pt 0;
    font-size: 9.5pt;
    line-height: 1.25;
  }}
  .doc-table tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .doc-table td p, .doc-table th p {{
    margin: 0 0 2pt 0;
    line-height: 1.22;
  }}
  .doc-table td p:last-child, .doc-table th p:last-child {{
    margin-bottom: 0;
  }}
  .doc-table td, .doc-table th {{
    word-wrap: break-word;
    overflow-wrap: break-word;
    vertical-align: top;
  }}
  .code-table {{
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 6pt 0 10pt 0;
  }}
  .code-table td {{
    border-radius: 3pt;
  }}
  .code-table p {{
    margin: 0 !important;
    line-height: 1.18 !important;
    white-space: pre-wrap;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    with open(out_html_path, 'w', encoding='utf-8') as f:
        f.write(doc_html)
    print(f"Wrote {out_html_path} ({os.path.getsize(out_html_path) / 1024:.1f} KB, {len(rel_media)} embedded images)")


if __name__ == '__main__':
    docx_in = sys.argv[1] if len(sys.argv) > 1 else 'public/FairLend_Research_Dissertation_Final.docx'
    html_out = sys.argv[2] if len(sys.argv) > 2 else '/tmp/fairlend_dissertation_print.html'
    convert(docx_in, html_out)
