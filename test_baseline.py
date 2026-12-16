import io,json,hashlib,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from nacl.signing import SigningKey
import baseline,updates as u

class Response(io.BytesIO):
    def geturl(self):return 'https://example.org/release'

class BaselineTest(unittest.TestCase):
    def test_merge_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);size,limit=baseline.FORMATS['ice_grips.bin']
            src=root/'src';src.mkdir()
            base=[bytes([i])*size for i in range(1,5)]
            (src/'ice_grips.bin').write_bytes(b''.join(base))
            local=bytes([9])*size+base[0]
            (root/'ice_grips.bin').write_bytes(local)
            n,how=baseline.merge(root/'ice_grips.bin',src/'ice_grips.bin')
            rows=baseline.records((root/'ice_grips.bin').read_bytes(),size)
            self.assertEqual(rows,[base[0],base[1],base[2],base[3],bytes([9])*size]);self.assertEqual(n,5);self.assertEqual(how,'合并去重')
            n,how=baseline.merge(root/'ice_grips.bin',src/'ice_grips.bin','init-only');self.assertEqual(how,'保留本机已有经验')
            n,how=baseline.merge(root/'ice_grips.bin',src/'ice_grips.bin','replace')
            self.assertEqual((root/'ice_grips.bin').read_bytes(),b''.join(base));self.assertEqual(how,'仓库基线覆盖本机')

    def test_pack_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'profile';src.mkdir();home=root/'home';home.mkdir()
            (src/'ice_live.bin').write_bytes(bytes([1])*29+bytes([2])*29)
            z=root/'profile.zip';baseline.pack(src,z)
            applied=baseline.apply_archive(z,home)
            self.assertEqual(applied[0][0],'ice_live.bin');self.assertEqual(applied[0][1],2)

    def test_manifest_backward_compatible(self):
        key=SigningKey.generate();blob=b'fixture'
        cfg=dict(repository='test/desk',public_key=key.verify_key.encode().hex(),mirrors=[])
        with tempfile.TemporaryDirectory() as tmp:
            u.HOME=Path(tmp);exe=u.HOME/'IceDesk.exe';exe.write_bytes(blob);prof=u.HOME/'profile.zip';prof.write_bytes(blob)
            size=len(blob);sha=hashlib.sha256(blob).hexdigest();v='9.2.1'
            info=dict(version=v,size=size,sha256=sha,signature=key.sign(u.payload('test/desk',v,size,sha)).signature.hex(),
                      profile=dict(size=size,sha256=sha,signature=key.sign(u.profile_payload('test/desk',v,size,sha)).signature.hex()))
            def open_resp(req,*args,**kwargs):
                url=req.full_url if hasattr(req,'full_url') else str(req)
                if url.endswith('latest.json'):return Response(json.dumps(info).encode())
                return Response(blob)
            with patch.object(u,'urlopen',side_effect=open_resp):
                found=u.check(cfg,lambda s:None);self.assertEqual(found['version'],v)
                a,p=u.download(cfg,found,lambda s:None,lambda n:None)
                self.assertEqual(p.read_bytes(),blob)
            info['profile']['sha256']='0'*64
            with patch.object(u,'urlopen',side_effect=lambda *a,**k:Response(json.dumps(info).encode())):
                self.assertRaises(RuntimeError,u.check,cfg,lambda s:None)

if __name__=='__main__':unittest.main()
