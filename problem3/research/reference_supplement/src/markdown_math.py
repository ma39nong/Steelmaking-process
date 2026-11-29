"""Normalize inline math to Markdown dollar delimiters without touching links/code."""
from .common import P

def normalize(text):
    bs=chr(92);out=[];fence=False;display=False
    for line in text.splitlines():
        if line.lstrip().startswith('```'):fence=not fence;out.append(line);continue
        if line.strip() in [bs+'[',bs+']','$$']:
            display=not display;out.append(line);continue
        if display:
            # Repair any legacy inline wrapping inside a display equation.
            import re
            line=re.sub(r'[$]([^$]+)[$]',lambda m:'('+m.group(1)+')',line)
            out.append(line);continue
        if fence or '$' in line:out.append(line);continue
        stack=[];spans=[];code=False;i=0
        while i<len(line):
            c=line[i]
            if c=='`':code=not code
            if code:i+=1;continue
            if c=='(':
                escaped=i>0 and line[i-1]==bs
                stack.append((i-1 if escaped else i,i,escaped))
            elif c==')' and stack:
                start,opening,explicit=stack.pop();closing=i-1 if i>0 and line[i-1]==bs else i
                content=line[opening+1:closing]
                has_cjk=any('\u4e00'<=v<='\u9fff' for v in content)
                is_link=start>0 and line[start-1]==']'
                if not is_link and not has_cjk and (explicit or closing!=i or any(v in content for v in [bs,'_','^','='])):
                    spans=[v for v in spans if not (start<=v[0] and v[1]<=i+1)]
                    spans.append((start,i+1,content))
            i+=1
        for start,end,content in sorted(spans,reverse=True):line=line[:start]+'$'+content+'$'+line[end:]
        out.append(line)
    return '\n'.join(line.rstrip() for line in out)+'\n'

def run():
    for p in P.rglob('*.md'):p.write_text(normalize(p.read_text()))
if __name__=='__main__':run()
