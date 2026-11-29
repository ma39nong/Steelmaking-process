"""Build the single current paper PDF from its editable Markdown source.

Dependencies: pip install pypandoc_binary playwright beautifulsoup4 pymupdf
A Chromium executable and real Times New Roman fonts are required locally.
Fonts and browser binaries are never copied into the repository.
"""
from pathlib import Path
import base64
import json
import os
import re
import subprocess
import tempfile
import pypandoc
import pymupdf as fitz
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

P = Path(__file__).resolve().parent
ROOT = P.parent
FONT_DIR = Path.home() / '.local/share/fonts/msttcore'


def main():
    fonts = {k: FONT_DIR / v for k, v in {
        'regular': 'Times.TTF', 'bold': 'Timesbd.TTF',
        'italic': 'Timesi.TTF', 'bolditalic': 'Timesbi.TTF'}.items()}
    for name, path in fonts.items():
        if not path.exists():
            raise FileNotFoundError(f'Real Times New Roman {name} missing: {path}')
        family = subprocess.check_output(['fc-scan', '--format', '%{family}', str(path)], text=True)
        if 'Times New Roman' not in family:
            raise ValueError(f'Unexpected font family: {family}')
    text = (P / '论文正文.md').read_text()
    for chapter in [entry['chapter'] for entry in json.loads((P/'sources.json').read_text())['frozen_sources']]:
        section=text.split(f'# {chapter} 问题',1)[1].split(f'# {chapter+1} ',1)[0]
        blocks=re.findall(r'\$\$(.*?)\$\$',section,re.S)
        labels=[re.findall(r'\\tag\{([^}]+)\}',block) for block in blocks]
        if labels!=[[f'{chapter}-{i}'] for i in range(1,len(blocks)+1)]:
            raise ValueError(f'Every display equation must be numbered consecutively in Chapter {chapter}')
    # texmath converts TeX to native MathML. Number labels remain editable text.
    text = re.sub(r'\\tag\{([^}]+)\}', r'\\qquad\\text{(\1)}', text)
    result = pypandoc.convert_text(text, to='html5', format='markdown+tex_math_dollars+pipe_tables+autolink_bare_uris-implicit_figures', extra_args=['--mathml', '--no-highlight', '--wrap=none'])
    soup = BeautifulSoup(result, 'html.parser')
    if soup.select('.math .math, .math > span.math'):
        raise ValueError('Nested math conversion')
    warnings = soup.select('span.math')
    # Failed conversion is returned as a TeX source span rather than MathML.
    failed = [str(x)[:160] for x in warnings if not x.find('math')]
    if failed:
        raise ValueError(f'Unconverted equations: {failed}')
    notation=next((t for t in soup.find_all('table') if t.find('th') and t.find('th').get_text()=='Symbol'),None)
    if notation is not None:
        notation['class']=['notation']
        for col in notation.find_all('colgroup'):
            col.decompose()
    for img in soup.find_all('img'):
        src = img['src']
        path = (P / src).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        img['src'] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
        # Pandoc may produce a figure already; explicitly keep the editable caption with it.
        parent = img.parent
        if parent.name == 'p' and parent.get_text(strip=True) == '':
            nxt = parent.find_next_sibling()
            if nxt and nxt.name == 'p' and nxt.get_text().startswith('Figure '):
                figure = soup.new_tag('figure')
                parent.wrap(figure)
                caption = soup.new_tag('figcaption')
                nxt.wrap(caption)
                figure.append(caption.extract())
    for p in list(soup.find_all('p')):
        if re.match(r'^Table [A-D\d]-', p.get_text()):
            p['class'] = ['table-caption']
            table = p.find_next_sibling()
            if table and table.name == 'table' and len(table.find_all('tr')) <= 14:
                group = soup.new_tag('div', attrs={'class': 'table-group'})
                p.wrap(group)
                group.append(table.extract())
    title = soup.find('h1')
    title['class'] = ['paper-title']
    for heading in soup.find_all('h1'):
        if re.match(r'^[567] |^参考文献|^附录', heading.get_text()):
            heading['class'] = ['major-chapter']
    # TOC follows the one-page abstract. It lists the actual current section hierarchy.
    toc = soup.new_tag('nav', attrs={'class': 'toc'})
    th = soup.new_tag('h1'); th.string = '目录'; toc.append(th)
    for heading in soup.find_all(['h1', 'h2']):
        if heading == title or heading.get_text() == '摘要':
            continue
        if not heading.get('id'):
            heading['id'] = 'section-' + str(len(toc.find_all('a')))
        row = soup.new_tag('p', attrs={'class': heading.name})
        anchor = soup.new_tag('a', href='#' + heading['id'])
        anchor.string = heading.get_text(); row.append(anchor); toc.append(row)
    chapter1 = next(h for h in soup.find_all('h1') if h.get_text().startswith('1 '))
    chapter1.insert_before(toc)
    css = '''
@page {size:A4; margin:20mm 22mm 20mm;}
@font-face{font-family:TNR;src:url("REGULAR");font-weight:400;font-style:normal}
@font-face{font-family:TNR;src:url("BOLD");font-weight:700;font-style:normal}
@font-face{font-family:TNR;src:url("ITALIC");font-weight:400;font-style:italic}
@font-face{font-family:TNR;src:url("BOLDITALIC");font-weight:700;font-style:italic}
*{box-sizing:border-box}
body{margin:0;color:#151515;font-family:TNR,"Noto Serif CJK SC";font-size:10.5pt;line-height:1.55;text-align:justify}
h1,h2,h3,h4{font-weight:700;line-height:1.35;break-after:avoid;page-break-after:avoid}
h1{font-size:17pt;margin:0 0 7mm;break-before:auto}
h1.major-chapter{break-before:page}
h2{font-size:13pt;margin:6mm 0 2.5mm}h3{font-size:11.5pt;margin:4mm 0 2mm}h4{font-size:10.5pt;margin:3mm 0 2mm}
h1.paper-title{font-size:21pt;text-align:center;line-height:1.5;margin:8mm 0 9mm;break-before:auto}
p{margin:0 0 2.7mm;orphans:3;widows:3}ol,ul{padding-left:6mm;margin:2mm 0 4mm}li{margin:1.8mm 0}
a{color:inherit;text-decoration:none;overflow-wrap:anywhere}
.framework-placeholder{height:55mm;margin:5mm 0 2mm;border:1px dashed #999;display:flex;align-items:center;justify-content:center;font-family:TNR;font-size:12pt;break-inside:avoid}
figure{margin:4mm 0 5mm;break-inside:avoid;text-align:center}
figure p{margin:0}img{max-width:100%;max-height:210mm;object-fit:contain}
figcaption{font-size:9pt;line-height:1.35;margin:2mm auto 0;text-align:left}
figcaption p{margin:0}figcaption em{font-style:normal}
table{border-collapse:collapse;width:100%;margin:1.5mm 0 4mm;table-layout:auto;font-size:8.3pt;line-height:1.3;text-align:center;font-family:TNR,"Noto Serif CJK SC"}
.notation td,.notation th{padding:.7mm 1mm}.notation th:nth-child(1){width:15%}.notation th:nth-child(2){width:65%}.notation th:nth-child(3){width:20%}
thead{display:table-header-group;border-top:1.2pt solid #222;border-bottom:.7pt solid #222}tbody{border-bottom:1pt solid #222}
th,td{padding:1.4mm 1.1mm;vertical-align:middle;overflow-wrap:normal}th{font-weight:700}tr{break-inside:avoid}
.table-caption{font-family:TNR;font-size:9pt;text-align:left;break-after:avoid;margin:3.5mm 0 1mm}
.table-group{break-inside:avoid} .table-group table{margin-top:0}
.math{font-family:TNR} math{font-family:"Noto Sans Math";font-size:1em}
math mi,math mn,math mtext{font-family:TNR}math mi{font-style:italic}math mi[mathvariant="normal"],math mn,math mtext{font-style:normal}
math[display="block"]{margin:2.7mm 0;break-inside:avoid;text-align:center}
p:has(math[display="block"]){break-inside:avoid;overflow:visible}
pre{font-family:TNR;font-size:8pt;line-height:1.35;white-space:pre-wrap;overflow-wrap:anywhere;margin:3mm 0 4mm;padding:3mm;border-top:.5pt solid #888;border-bottom:.5pt solid #888;tab-size:4}
code{font-family:TNR;font-size:.92em;overflow-wrap:anywhere}pre code{font-size:inherit}pre span{font-family:inherit}
.toc{break-before:page;break-after:page;text-align:left}.toc h1{break-before:auto}.toc a{display:flex;justify-content:space-between;gap:4mm}.page-reference{min-width:6mm;text-align:right}.toc p{margin:.7mm 0;font-size:9pt;line-height:1.2}.toc .h1{font-weight:700;margin-top:1.5mm}.toc .h2{padding-left:5mm;font-size:9pt}
'''
    for key, path in fonts.items():
        css = css.replace(key.upper(), path.as_uri())
    html = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>APMCM B</title><style>' + css + '</style></head><body>' + str(soup) + '</body></html>'
    browser_path = os.environ.get('CHROMIUM', '/opt/google/chrome/chrome')
    with tempfile.TemporaryDirectory(prefix='apmcm-paper-') as tmp, sync_playwright() as pw:
        local = Path(tmp)/'paper.html'; local.write_text(html)
        browser = pw.chromium.launch(executable_path=browser_path, headless=True, args=['--no-sandbox','--allow-file-access-from-files'])
        page = browser.new_page(viewport={'width': 628, 'height': 1000})
        page.goto(local.as_uri(), wait_until='load')
        page.evaluate('document.fonts.ready')
        # Fit only long display equations to the same paper width, keeping all math visible.
        scaled = page.evaluate('''() => {
          const out=[];
          for(const m of document.querySelectorAll('math[display="block"]')){
            const w=m.getBoundingClientRect().width, actual=m.scrollWidth;
            if(actual>w+1){const ratio=w/actual;m.style.fontSize=(ratio*100)+'%';out.push({ratio,text:m.textContent.slice(0,70)});}
          }
          return out;
        }''')
        page.pdf(path=str(P/'论文.pdf'), prefer_css_page_size=True, print_background=True, display_header_footer=True,
                 header_template='<div style="font-family:Times New Roman;font-size:8px;width:100%;margin:0 22mm;color:#666">APMCM Problem B</div>',
                 footer_template='<div style="font-family:Times New Roman;font-size:9px;text-align:center;width:100%"><span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        # Resolve the clickable contents against the actual first-pass PDF pages.
        draft=fitz.open(P/'论文.pdf')
        page_texts=[re.sub(r'\s+','',p.get_text()) for p in draft]
        contents={}
        for anchor in toc.find_all('a'):
            key=re.sub(r'\s+','',anchor.get_text())
            found=[i+1 for i,t in enumerate(page_texts[2:],2) if (t.startswith(key) if key=='参考文献' else key in t)]
            if not found:
                raise AssertionError('Contents heading not found: '+anchor.get_text())
            contents[anchor['href']]=found[0]
        draft.close()
        page.evaluate('''mapping => {
            for(const a of document.querySelectorAll('.toc a')) {
                const label=document.createElement('span');
                label.className='page-reference';
                label.textContent=mapping[a.getAttribute('href')];
                a.appendChild(label);
            }
        }''', contents)
        page.pdf(path=str(P/'论文.pdf'), prefer_css_page_size=True, print_background=True, display_header_footer=True,
                 header_template='<div style="font-family:Times New Roman;font-size:8px;width:100%;margin:0 22mm;color:#666">APMCM Problem B</div>',
                 footer_template='<div style="font-family:Times New Roman;font-size:9px;text-align:center;width:100%"><span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        browser.close()
    font_report = subprocess.check_output(['pdffonts', str(P/'论文.pdf')], text=True)
    if 'TimesNewRoman' not in font_report.replace('-', ''):
        raise AssertionError('Times New Roman not found in embedded PDF fonts')
    print(json.dumps({'figures':len(soup.find_all('img')),'tables':len(soup.find_all('table')),'mathml':len(soup.find_all('math')),'scaled_equations':scaled,'fonts_embedded':all('yes' in line for line in font_report.splitlines()[2:]),'text_font':'Times New Roman','cjk_font':'Noto Serif CJK SC','special_math_font':'Noto Sans Math'},ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
