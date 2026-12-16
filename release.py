import hashlib,sys,json,os
from pathlib import Path
from nacl.signing import SigningKey
import updates as u

if __name__=='__main__':
    if sys.argv[1:]==['init']:
        path=Path.home()/'IceDesk-release.key'
        key=SigningKey.generate()
        with path.open('x',encoding='ascii') as out:out.write(key.encode().hex())
        print('Private key saved outside repo:',path)
        print('public_key:',key.verify_key.encode().hex())
    else:
        cfg=u.config();name=u.repo(cfg)
        key=SigningKey(bytes.fromhex(Path(os.environ.get('ICE_SIGN_FILE',Path.home()/'IceDesk-release.key')).read_text().strip()))
        if key.verify_key.encode().hex()!=cfg['public_key']:raise ValueError('Wrong public key')
        app=u.HOME/'dist'/'IceDesk.exe';size=app.stat().st_size;sha=hashlib.sha256(app.read_bytes()).hexdigest()
        sig=key.sign(u.payload(name,u.VERSION,size,sha)).signature.hex()
        app.with_name('latest.json').write_text(json.dumps(dict(version=u.VERSION,size=size,sha256=sha,signature=sig)),encoding='utf8')
        print('GitHub Release v'+u.VERSION+': upload dist/IceDesk.exe and dist/latest.json')
