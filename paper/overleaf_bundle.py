"""Export the canonical Markdown as a real APMCM XeLaTeX project."""
from pathlib import Path
import argparse,hashlib,io,json,re,subprocess,zipfile
from PIL import Image
import pymupdf as fitz

P=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--template',type=Path,required=True);args=parser.parse_args()
    md=(P/'论文正文.md').read_text();files={}
    def picture(match):
        alt,source=match.groups();path=(P/source).resolve()
        name='figures/'+('paper_' if path.parent==P/'figures' else path.parent.parent.name+'_')+path.stem+'.pdf'
        if name in files:raise ValueError('Duplicate figure asset: '+name)
        # Keep the redrawn framework vector-sharp, including embedded TNR text.
        if path == P/'figures'/'framework.png':
            files[name]=path.with_suffix('.pdf').read_bytes()
        else:
            image=Image.open(path).convert('RGB')
            stream=io.BytesIO();image.save(stream,format='PNG',optimize=True)
            document=fitz.open(stream=stream.getvalue(),filetype='png')
            files[name]=document.convert_to_pdf()
        return f'![{alt}]({name})'
    md=re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',picture,md)
    files['manuscript.md']=md.encode()
    with zipfile.ZipFile(args.template) as archive:
        for item in archive.infolist():
            name=Path(item.filename).name
            if name in ['apmcmthesis.cls','apmcmthesis.cfg']:
                files[name]=archive.read(item.filename)
    # Express Unicode subscripts/superscripts using the genuine TNR digit glyphs.
    subs=str.maketrans('₀₁₂₃₄₅₆₇₈₉ₐᵢ','0123456789ai')
    sups=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-')
    md=re.sub('[₀₁₂₃₄₅₆₇₈₉ₐᵢ]+',lambda m:r'\textsubscript{'+m[0].translate(subs)+'}',md)
    md=re.sub('[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+',lambda m:r'\textsuperscript{'+m[0].translate(sups)+'}',md)
    body=md.split('# 1 引言',1)[1];body='# 1 引言'+body
    body=re.sub(r'^(#+) \d+(?:\.\d+)*\s+',r'\1 ',body,flags=re.M)
    body=re.sub(r'^# (参考文献|附录[^\n]+)$',r'# \1 {.unnumbered}',body,flags=re.M)
    body=re.sub(r'^(#{2,}) ([A-D]\.\d+[^\n]*)$',r'\1 \2 {.unnumbered}',body,flags=re.M)
    body=body.replace('<div class="framework-placeholder">Overall framework (figure reserved)</div>',r'\begin{center}\fbox{\parbox[c][45mm][c]{0.9\linewidth}{\centering Overall framework (figure reserved)}}\end{center}')
    # Use a known installed Pandoc when available; no TeX program is executed here.
    import shutil
    pandoc=shutil.which('pandoc')
    if not pandoc:
        import pypandoc
        pandoc=pypandoc.get_pandoc_path()
    # Link prose references while leaving formulas, code, captions and tables intact.
    def link_prose(value):
        value=re.sub(r'(图|表)\s*([1-7ABC]-\d+)(?!\d)',lambda m:r'\hyperlink{'+('fig-' if m[1]=='图' else 'tab-')+m[2]+'}{'+m[0]+'}',value)
        value=re.sub(r'式[（(]([5AC]-\d+)[）)]',lambda m:r'\hyperlink{eq-'+m[1]+'}{'+m[0]+'}',value)
        value=re.sub(r'附录([ABCD])',lambda m:r'\hyperlink{app-'+m[1]+'}{'+m[0]+'}',value)
        def cite(m):
            numbers=list(map(int,re.findall(r'\d+',m[1])))
            if not numbers or max(numbers)>15 or min(numbers)<1:return m[0]
            linked=re.sub(r'\d+',lambda n:r'\hyperlink{ref-'+n[0]+'}{'+n[0]+'}',m[1])
            return r'\paperCite{['+linked+']}'
        return re.sub(r'\[([\d–—,\-]+)\]',cite,value)
    lines=[];in_code=False;in_display=False
    for line in body.splitlines():
        if line.startswith('```'):in_code=not in_code;lines.append(line);continue
        if line.strip()=='$$':in_display=not in_display;lines.append(line);continue
        bibliography_item=re.match(r'^\[(\d+)\] ',line)
        if bibliography_item:
            line=r'\hypertarget{ref-'+bibliography_item[1]+'}{}'+line
        elif not in_code and not in_display and not line.startswith(('#','|','![','**Figure','**Table')):
            parts=re.split(r'(\$[^$]*\$)',line)
            line=''.join(part if i%2 else link_prose(part) for i,part in enumerate(parts))
        lines.append(line)
    body='\n'.join(lines)
    latex=subprocess.run([pandoc,'-f','markdown+tex_math_dollars+autolink_bare_uris-implicit_figures','-t','latex','--listings','--wrap=none'],input=body,text=True,check=True,capture_output=True).stdout
    latex=latex.replace(r'\def\LTcaptype{none}',r'\def\LTcaptype{table}')
    latex=latex.replace(r'\begin{longtable}',r'\small\setlength{\tabcolsep}{3pt}\begin{longtable}')
    latex=re.sub(r'\\passthrough\{\\lstinline!(.*?)!\}',lambda m:(r'\texttt{'+m[1].replace('/', r'/\allowbreak ').replace(r'\_',r'\_\allowbreak ')+'}') if any(ord(c)>127 for c in m[1]) else r'\nolinkurl{'+m[1].replace(r'\_', '_')+'}',latex)
    latex=re.sub(r'(\\pandocbounded\{[^\n]+)\n\n\\textbf\{(Figure [^\n]+)\}',lambda m:r'\begin{figure}[!htbp]\centering'+'\n'+m[1]+'\n'+r'\par\small \textbf{'+m[2]+'}'+'\n'+r'\end{figure}',latex)
    latex=latex.replace(r'supplement\_v1/results/svd\_conventions.csv',r'\nolinkurl{supplement_v1/results/svd_conventions.csv}')
    latex=latex.replace(r'\section*{参考文献}',r'\clearpage\section*{参考文献}').replace(r'\section*{附录A ',r'\clearpage\section*{附录A ')
    # Put the editable title inside longtable's header so it cannot be orphaned.
    latex=re.sub(r'\\textbf\{(Table [^\n]*)\}\n\n(?:\\FloatBarrier\n)?(\{\\def\\LTcaptype\{table\}.*?\\begin\{longtable\}.*?)(\\toprule)',lambda m:m[2]+r'\caption*{\textbf{'+m[1]+r'}}\\'+'\n'+m[3],latex,flags=re.S)
    # Close every continued table at the preceding page bottom.
    latex=latex.replace(r'\endhead',r'\endhead'+'\n'+r'\bottomrule\noalign{}'+'\n'+r'\endfoot')
    # Preserve established widths when changing Markdown column alignment.
    # Pandoc otherwise derives different widths from colon markers alone.
    table_widths={'4-1': ['0.18', '0.64', '0.18'], 'A-9': ['0.1111', '0.1481', '0.1481', '0.1481', '0.1481', '0.1481', '0.1481'], '5-3': ['0.2000', '0.2667', '0.2667', '0.2667'], 'B-5': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], 'B-6': ['0.1667', '0.1667', '0.1667', '0.1667', '0.1667', '0.1667'], '5-5': ['0.2500', '0.2500', '0.2500', '0.2500'], 'B-7': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], 'B-8': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], '5-6': ['0.1429', '0.1429', '0.1429', '0.1429', '0.1429', '0.1429', '0.1429'], 'C-5': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], 'A-4': ['0.2000', '0.2667', '0.2667', '0.2667'], 'A-7': ['0.1304', '0.1739', '0.1739', '0.1739', '0.1739', '0.1739'], 'B-1': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], 'B-2': ['0.1667', '0.1667', '0.1667', '0.1667', '0.1667', '0.1667'], 'B-3': ['0.2500', '0.2500', '0.2500', '0.2500'], 'B-4': ['0.1429', '0.1429', '0.1429', '0.1429', '0.1429', '0.1429', '0.1429'], 'C-1': ['0.2000', '0.2000', '0.2000', '0.2000', '0.2000'], 'D-1': ['0.5000', '0.5000']}
    def align_table_widths(match):
        block=match[0];caption=re.search(r'Table ([\w-]+)\s',block)
        if caption and caption[1] in table_widths:
            widths=iter(table_widths[caption[1]])
            block=re.sub(r'\\real\{[\d.]+\}',lambda m:r'\real{'+next(widths)+'}',block)
        return block
    latex=re.sub(r'\\begin\{longtable\}.*?\\end\{longtable\}',align_table_widths,latex,flags=re.S)
    # Stable destinations do not depend on figure/table counters or page numbers.
    latex=re.sub(r'(\\begin\{figure\}\[!htbp\]\\centering)(.*?)(\\end\{figure\})',lambda m:m[1]+'\n'+r'\hypertarget{fig-'+re.search(r'Figure ([1-7ABC]-\d+)\s',m[2])[1]+'}{}'+m[2]+m[3],latex,flags=re.S)
    latex=re.sub(r'\\caption\*\{\\textbf\{Table ([1-7ABCD]-\d+) ',lambda m:r'\caption*{\hypertarget{tab-'+m[1]+'}{}'+r'\textbf{Table '+m[1]+' ',latex)
    def equation_target(m):
        tag=re.search(r'\\tag\{([^}]+)\}',m[1])
        return (r'\hypertarget{eq-'+tag[1]+'}{}'+'\n' if tag else '')+m[0]
    latex=re.sub(r'\\\[(.*?)\\\]',equation_target,latex,flags=re.S)
    latex=re.sub(r'(\\section\*\{附录([ABCD])[^}]*\})',lambda m:r'\hypertarget{app-'+m[2]+'}{}'+'\n'+m[1],latex)
    abstract=md.split('## 摘要',1)[1].split('**关键词：**',1)[0].strip()
    abstract=subprocess.run([pandoc,'-f','markdown+tex_math_dollars+autolink_bare_uris','-t','latex','--wrap=none'],input=abstract,text=True,check=True,capture_output=True).stdout
    title=md.splitlines()[0].removeprefix('# ')
    keywords=md.split('**关键词：**',1)[1].splitlines()[0].strip().replace('；',r'\enspace ')
    preamble=r'''% Editable Chinese manuscript exported from manuscript.md.
% Compiler: XeLaTeX. Real Times New Roman must be available.
% Genuine template typesetting; no embedded preview PDF.
\PassOptionsToPackage{no-math}{fontspec}
\documentclass{apmcmthesis}
\usepackage{hyperref,xurl,bookmark,adjustbox,calc,etoolbox,placeins,caption}
\hypersetup{hidelinks,pdfborder={0 0 0}}
\newcommand{\passthrough}[1]{#1}
\newcommand{\paperCite}[1]{\textsuperscript{\normalfont\scriptsize #1}}
\setmonofont{Times New Roman}
\setsansfont{Times New Roman}
\setCJKmainfont[BoldFont=FandolSong-Bold.otf,ItalicFont=FandolKai-Regular.otf,BoldItalicFont=FandolKai-Regular.otf]{FandolSong-Regular.otf}
\AtBeginEnvironment{longtable}{\small}
\pretocmd{\section}{\FloatBarrier}{}{}

\setlength{\emergencystretch}{2em}
\allowdisplaybreaks
\renewcommand{\topfraction}{0.90}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.75}
\setlength{\textfloatsep}{12pt plus 2pt minus 2pt}
\usepackage{mathspec}
\setmathsfont(Digits,Latin){Times New Roman}
\setmathrm{Times New Roman}
\setmathsf{Times New Roman}
\newcommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\newcommand{\pandocbounded}[1]{\begin{adjustbox}{max width=\linewidth,max totalheight=.80\textheight,keepaspectratio}#1\end{adjustbox}}
\lstset{basicstyle=\small\rmfamily,breaklines=true,breakatwhitespace=false,columns=fullflexible}
\normalem
\tihao{B}
\baominghao{apmcm26307466}
\begin{document}
\pagestyle{frontmatterstyle}
\begin{abstract}
'''
    files['main.tex']=(preamble+'\\begin{center}\\Large\\bfseries '+title+'\\end{center}\n'+r'\noindent\hspace*{2em}'+abstract+'\n'+r'\keywords{'+keywords+'}'+r'''
\end{abstract}
\newpage\tableofcontents\newpage
\pagestyle{mainmatterstyle}\setcounter{page}{1}
'''+latex+'\n\\end{document}\n').encode()
    files['README.md']='# APMCM B 中文工作稿\n\n独立工程，与CCC无关。main.tex为真正可编辑的模板正文，使用XeLaTeX编译。\n正文从manuscript.md导出；apmcmthesis.cls和cfg逐字取自用户模板。\nfigures/包含正文及按三问排列的精选附录图。英文和数学拉丁字母、数字使用真实Times New Roman；\n特殊数学符号由TeX数学字体提供，中文使用Fandol。字体文件不随包分发。\nFramework及共用Notation已随三问复审完成；正文按同事Word的5.1—5.3框架组织。\n'.encode()
    (P/'main.tex').write_bytes(files['main.tex'])
    out=P/'APMCM_B_Chinese.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):z.writestr(name,data)
    manifest={'archive':out.name,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'files':len(files),'figures':len([x for x in files if x.startswith('figures/')]),'default_entry':'main.tex','default_entry_role':'Editable APMCM template manuscript','compiler':'XeLaTeX','font_files_included':False}
    previous=P/'overleaf_manifest.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        for key in ['project_name','project_url','ccc_modified']:
            if key in old:manifest[key]=old[key]
    (P/'overleaf_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False))

if __name__=='__main__':main()
