import hashlib, json, os, re, sys, subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from nacl.signing import VerifyKey

VERSION='2.1.0'
HOME=Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
CONFIG=HOME/'config.json'


def config():
    if not CONFIG.exists():
        CONFIG.write_bytes((Path(__file__).parent/'config.json').read_bytes())
    return json.loads(CONFIG.read_text(encoding='utf-8-sig'))


def repo(cfg):
    name=cfg['repository'].strip().rstrip('/').removeprefix('https://github.com/').removesuffix('.git')
    if not re.fullmatch(r'[\w-]+/[\w-][\w.-]*',name,re.ASCII):
        raise ValueError('请先在 config.json 填写 repository：用户名/仓库名')
    return name


def version(s):
    if not re.fullmatch(r'\d{1,6}\.\d{1,6}\.\d{1,6}',s):
        raise ValueError('版本号格式无效')
    return tuple(map(int,s.split('.')))


def payload(name,v,size,digest):
    return f'IceDesk|{name}|{v}|{size}|{digest}'.encode()


def sources(cfg,url,operation,notice):
    errors=[]
    for i,template in enumerate(['{url}']+cfg.get('mirrors',[])):
        try:
            address=template.replace('{url}',url)
            if not address.startswith('https://'):
                raise ValueError('仅允许 HTTPS')
            notice('GitHub' if not i else f'切换镜像 {i}')
            with urlopen(Request(address,headers={'User-Agent':'IceDesk/'+VERSION}),timeout=8) as resp:
                if not resp.geturl().startswith('https://'):
                    raise ValueError('拒绝非 HTTPS 跳转')
                return operation(resp)
        except Exception as exc:
            errors.append(str(exc) or type(exc).__name__)
    raise RuntimeError('所有来源均不可用：'+' / '.join(errors)[:260])


def check(cfg,notice):
    name=repo(cfg)
    def parse(resp):
        info=json.loads(resp.read(16384))
        v=info['version']; size=info['size']; sha=info['sha256']
        if not isinstance(size,int) or not 0<size<=512*1024**2 or not re.fullmatch('[0-9a-f]{64}',sha):
            raise ValueError('发布清单格式错误')
        if not cfg.get('public_key'):
            raise ValueError('请配置发布签名公钥 public_key')
        VerifyKey(bytes.fromhex(cfg['public_key'])).verify(payload(name,v,size,sha),bytes.fromhex(info['signature']))
        return info if version(v)>version(VERSION) else None
    return sources(cfg,f'https://github.com/{name}/releases/latest/download/latest.json',parse,notice)


def download(cfg,info,notice,progress):
    dest=HOME/'IceDesk.update.part'
    def fetch(resp):
        digest=hashlib.sha256(); count=0
        with dest.open('wb') as out:
            while chunk:=resp.read(256*1024):
                count+=len(chunk)
                if count>info['size']:
                    raise ValueError('更新包过大')
                digest.update(chunk); out.write(chunk); progress(100*count/info['size'])
        if count!=info['size'] or digest.hexdigest()!=info['sha256']:
            raise ValueError('更新包完整性校验失败')
        return dest
    return sources(cfg,f"https://github.com/{repo(cfg)}/releases/download/v{info['version']}/IceDesk.exe",fetch,notice)


def install(dest):
    exe=Path(sys.executable)
    if not getattr(sys,'frozen',False):
        raise ValueError('源码模式请重新构建应用')
    backup=exe.with_suffix('.exe.bak')
    os.replace(exe,backup)
    try:
        os.replace(dest,exe)
        subprocess.Popen([str(exe)],env=dict(os.environ,PYINSTALLER_RESET_ENVIRONMENT='1'))
    except Exception:
        os.replace(backup,exe)
        raise
