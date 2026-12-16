import hashlib,sys,json,os
from pathlib import Path
from nacl.signing import SigningKey
import updates as u
import baseline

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
        info=dict(version=u.VERSION,size=size,sha256=sha,signature=sig)
        source=Path(__file__).resolve().parent/'profile'
        archive=app.with_name('profile.zip')
        files=baseline.pack(source,archive)
        pd=baseline.digest(archive);ps=archive.stat().st_size
        psig=key.sign(u.profile_payload(name,u.VERSION,ps,pd)).signature.hex()
        info['profile']=dict(size=ps,sha256=pd,signature=psig,files=[p.name for p in files])
        app.with_name('latest.json').write_text(json.dumps(info),encoding='utf8')
        print('GitHub Release v'+u.VERSION+': upload dist/IceDesk.exe, dist/latest.json, dist/profile.zip')
