"""Remove Matplotlib serialization trailing spaces; do not change plotted geometry."""
from problem3.continuous.src.common import BASE

def run():
    for p in (BASE/'final/figures').glob('*.svg'):
        text=p.read_text();clean='\n'.join(line.rstrip() for line in text.splitlines())+'\n'
        if clean!=text:p.write_text(clean)
if __name__=='__main__':run()
