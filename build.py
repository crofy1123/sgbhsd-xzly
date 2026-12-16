import os,sys,subprocess
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
subprocess.run([sys.executable,'-m','PyInstaller','--noconfirm','--onefile','--windowed','--noupx','--log-level','ERROR','--name','IceDesk','--add-data','config.json;.', '--hidden-import','_cffi_backend','--hidden-import','baseline','--collect-all','rapidocr_onnxruntime','--collect-binaries','onnxruntime','--hidden-import','pywinauto.controls.uiawrapper','--exclude-module','torch','--exclude-module','matplotlib','--exclude-module','pandas','--exclude-module','scipy','--exclude-module','IPython','app.py'],check=True)
