"""Builds dist/contract-reader.zip with only what someone needs to run the app.

python make_zip.py
The 4 GB trained model is not in it: start.py downloads Qwen3-1.7B and adds the 33 MB add-on.
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
FILES = ['start.py', 'app.py', 'requirements.txt', 'README.md', 'app/page.html',
         'models/contract-reader-lora.safetensors', 'train/merge.py',
         *[f'engine/{f}' for f in ('__init__.py', 'cache.py', 'engine.py', 'model.py')],
         *[f'reader/{f}' for f in ('__init__.py', 'ask.py', 'clauses.py', 'contract.py', 'notice.py', 'places.py')],
         *[str(p.relative_to(HERE)).replace('\\', '/') for p in sorted((HERE / 'app/examples').iterdir())]]

out = HERE / 'dist' / 'contract-reader.zip'
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(HERE / f, f'contract-reader/{f}')
print(out, f'{out.stat().st_size / 2**20:.1f} MB')
