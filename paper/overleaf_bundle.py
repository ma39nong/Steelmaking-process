"""Package the current Chinese source and preview into a separate Overleaf project.

main.tex preserves the audited PDF and its embedded fonts. editable.tex is the
editable XeLaTeX export; it requires genuine Times New Roman in the target
compiler environment. Fonts are deliberately excluded from this archive.
"""
from pathlib import Path
import argparse,hashlib,json,re,subprocess,tempfile,zipfile

P=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--template',type=Path,required=True);args=parser.parse_args()
    md=(P/'论文正文.md').read_text();files={}
    def picture(match):
        alt,source=match.groups();path=(P/source).resolve()
        name='figures/'+path.parent.parent.name+'_'+path.name
        if name in files and files[name]!=path.read_bytes():raise ValueError('Asset collision')
        files[name]=path.read_bytes();return f'![{alt}]({name})'
    md=re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',picture,md)
    files['manuscript.md']=md.encode();files['paper.pdf']=(P/'论文.pdf').read_bytes()
    with zipfile.ZipFile(args.template) as archive:
        for item in archive.infolist():
            name=Path(item.filename).name
            if name in ['apmcmthesis.cls','apmcmthesis.cfg']:
                files[name]=archive.read(item.filename)
    body=md.split('# 1 引言',1)[1];body='# 1 引言'+body
    body=re.sub(r'^(#+) \d+(?:\.\d+)*\s+',r'\1 ',body,flags=re.M)
    body=re.sub(r'^# (参考文献|附录[^\n]+)$',r'# \1 {.unnumbered}',body,flags=re.M)
    body=body.replace('<div class="framework-placeholder">Overall framework (figure reserved)</div>',r'\begin{center}\fbox{\parbox[c][45mm][c]{0.9\linewidth}{\centering Overall framework (figure reserved)}}\end{center}')
    # Use a known installed Pandoc when available; no TeX program is executed here.
    import shutil
    pandoc=shutil.which('pandoc')
    if not pandoc:
        import pypandoc
        pandoc=pypandoc.get_pandoc_path()
    latex=subprocess.run([pandoc,'-f','markdown+tex_math_dollars-implicit_figures','-t','latex','--listings','--wrap=none'],input=body,text=True,check=True,capture_output=True).stdout
    abstract=md.split('## 摘要',1)[1].split('**关键词：**',1)[0].strip()
    preamble=r'''% Editable Chinese manuscript exported from manuscript.md.
% Compiler: XeLaTeX. Real Times New Roman must be available.
% Keep main.tex as the audited preview until this export has passed full QA.
\documentclass{apmcmthesis}
\usepackage{hyperref,xurl,bookmark,adjustbox}
\usepackage{mathspec}
\setmathsfont(Digits,Latin){Times New Roman}
\newcommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\newcommand{\pandocbounded}[1]{\begin{adjustbox}{max width=\linewidth,max totalheight=.85\textheight,keepaspectratio}#1\end{adjustbox}}
\lstset{basicstyle=\small\rmfamily,breaklines=true,columns=fullflexible}
\normalem
\tihao{B}
\baominghao{apmcm26307466}
\begin{document}
\pagestyle{frontmatterstyle}
\begin{abstract}
'''
    files['editable.tex']=(preamble+abstract+r'''
\keywords{火焰光谱\quad 鲁棒低秩补全\quad 工艺量重构\quad 跨炉次预测}
\end{abstract}
\newpage\tableofcontents\newpage
\pagestyle{mainmatterstyle}\setcounter{page}{1}
'''+latex+'\n\\end{document}\n').encode()
    files['main.tex']=r'''% Audited PDF preview, preserving embedded Times New Roman fonts.
% The editable Chinese source is manuscript.md; editable.tex is its LaTeX export.
% Do not silently substitute fonts to compile editable.tex.
\documentclass[a4paper]{article}
\usepackage{pdfpages}
\pagestyle{empty}
\begin{document}
\includepdf[pages=-,pagecommand={},fitpaper=true]{paper.pdf}
\end{document}
'''.encode()
    files['README.md']='''# APMCM B 中文工作稿

这是独立工程，与CCC无关。

- manuscript.md：当前统一中文稿，源自本地paper/论文正文.md。
- paper.pdf：已验收的排版预览，全部图表和公式均在其中。
- main.tex：默认的PDF预览入口，只装订paper.pdf，保留已嵌入字体。
- editable.tex：中文稿的可编辑LaTeX导出，需XeLaTeX和真实Times New Roman，尚未完成该导出的全面排版验收。它不是已验收PDF的重新生成入口。
- figures/：18幅正文图。
- apmcmthesis.cls、apmcmthesis.cfg：用户提供的APMCM模板依赖。

Framework暂留图位，第四章Notation待三问正文与公式最终统一后填写。
暂以本地中文Markdown为唯一维护主稿，修改后重新导出；不并行修改两份正文。
工程不包含原始数据、字体文件或学校、姓名。队伍编号沿用用户提供的前三章PDF。
'''.encode()
    out=P/'APMCM_B_Chinese.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):z.writestr(name,data)
    manifest={'archive':out.name,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'files':len(files),'figures':len([x for x in files if x.startswith('figures/')]),'default_entry':'main.tex','default_entry_role':'Audited PDF preview, not a recompiled editable manuscript','editable_export':'editable.tex','font_files_included':False}
    previous=P/'overleaf_manifest.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        for key in ['project_name','project_url','ccc_modified']:
            if key in old:manifest[key]=old[key]
    (P/'overleaf_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False))

if __name__=='__main__':main()
