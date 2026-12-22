"""Sets everything up and opens Contract Reader. Run it again any time; only the first start is slow.

python start.py

First start: installs the Python packages (PyTorch for NVIDIA cards, about 3 GB), downloads Qwen3-1.7B
from Hugging Face (3.4 GB), adds my trained add-on to it, then opens the page. Nothing leaves your computer
after that: contracts are read on your own graphics card.
"""
import shutil, subprocess, sys, threading, time, urllib.request, venv, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / '.venv-app'
PY = ENV / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
URL = 'http://127.0.0.1:8014'
TORCH = ['torch==2.11.0', '--index-url', 'https://download.pytorch.org/whl/cu128']
QWEN = 'https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/'
FILES = ['config.json', 'tokenizer.json', 'LICENSE', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
BASE, TRAINED, ADDON = HERE / 'models/qwen3-1.7b', HERE / 'models/contract-reader', HERE / 'models/contract-reader-lora.safetensors'


def get(url):
    try:
        return urllib.request.urlopen(url, timeout=3).read()
    except OSError:
        return None


def gpu():
    if not shutil.which('nvidia-smi'):
        sys.exit('Contract Reader needs an NVIDIA graphics card with at least 6 GB of memory, and its driver.')


def packages():
    done, wanted = ENV / 'installed.txt', (HERE / 'requirements.txt').read_text() + ' '.join(TORCH)
    if PY.exists() and done.exists() and done.read_text() == wanted:
        return
    print('Installing the Python packages (the first time this takes a few minutes)...')
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    if subprocess.run([PY, '-m', 'pip', '--version'], capture_output=True).returncode:
        subprocess.run([PY, '-m', 'ensurepip'], check=True, capture_output=True)
    pip =[PY, '-m', 'pip', 'install', '-q', '--disable-pip-version-check']
    subprocess.run(pip + TORCH, check=True)
    subprocess.run(pip + ['-r', HERE / 'requirements.txt'], check=True)
    done.write_text(wanted)


def download(name):
    path = BASE / name
    if path.exists():
        return
    part = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(QWEN + name, timeout=60) as r, open(part, 'wb') as f:
        size, got, last = int(r.headers.get('Content-Length', 0)), 0, 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if size > 50e6 and time.time() - last > 2:
                print(f'  {name}: {got / 1e9:.2f} of {size / 1e9:.2f} GB', flush=True)
                last = time.time()
    part.replace(path)


def model():
    if (TRAINED / 'model.safetensors').exists():
        return
    print('Downloading Qwen3-1.7B from Hugging Face (3.4 GB, only the first time)...')
    BASE.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)
    print('Adding my trained add-on to it...')
    subprocess.run([PY, '-c', 'import sys; sys.path.insert(0, "."); from pathlib import Path; from train.merge import merge; '
                    f'merge(Path(r"{BASE}"), Path(r"{ADDON}"), Path(r"{TRAINED}"))'], check=True, cwd=HERE)


def open_page():
    for _ in range(600):
        if get(URL + '/api/state') is not None:
            print(f'Ready: {URL}  (press Ctrl+C here to stop)')
            return webbrowser.open(URL)
        time.sleep(1)


if __name__ == '__main__':
    if sys.version_info < (3, 11):
        sys.exit('This needs Python 3.11 or newer: https://www.python.org/downloads')
    if get(URL + '/api/state') is not None:
        print(f'Already running: {URL}')
        webbrowser.open(URL)
        sys.exit()
    try:
        gpu()
        packages()
        model()
        threading.Thread(target=open_page, daemon=True).start()
        subprocess.run([PY, '-X', 'utf8', HERE / 'app.py'], cwd=HERE)
    except subprocess.CalledProcessError as e:
        sys.exit(f'This step failed: {" ".join(map(str, e.cmd))}')
    except OSError as e:
        sys.exit(f'Something went wrong: {e}. Check your internet connection and run this again.')
    except KeyboardInterrupt:
        pass
