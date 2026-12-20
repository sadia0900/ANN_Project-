"""Bundle everything Colab needs into ONE zip: python -m src.make_colab_pack
Contains: src/*.py, splits/*.csv, data/processed/w10_s10_X.npy + w10_s10_meta.csv  (about 1 GB).
Upload the zip to Google Drive, then run notebooks/b2_colab.ipynb in Colab.
"""
import zipfile
from src.config import ROOT, PROC_DIR

OUT = ROOT / 'ann_colab.zip'
files = list((ROOT / 'src').glob('*.py')) + list((ROOT / 'splits').glob('*.csv'))
files += [PROC_DIR / 'w10_s10_X.npy', PROC_DIR / 'w10_s10_meta.csv']

with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_STORED) as z:   # STORED: the .npy barely compresses, this is faster
    for f in files:
        z.write(f, f.relative_to(ROOT).as_posix())
        print('added', f.relative_to(ROOT))
print(f'\nwrote {OUT}  ({OUT.stat().st_size / 1e6:.0f} MB)')
