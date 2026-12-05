"""Join a run and its restart into one output folder: rows of the base run up to the restart step, then the restart."""
import os, shutil, sys, glob
base, cont, out, step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
shutil.copy(base + '/fault.txt', out)
for f in glob.glob(base + '/EVO_*.txt'):
    name = os.path.basename(f)
    rows = open(f).read().splitlines()[:step]
    rows += open(cont + '/' + name).read().splitlines()
    open(out + '/' + name, 'w').write('\n'.join(rows) + '\n')
meta = open(base + '/meta.txt').read() + '\n--- merged with restart ---\n' + open(cont + '/meta.txt').read()
open(out + '/meta.txt', 'w').write(meta)
