import io,json,hashlib,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from nacl.signing import SigningKey
import updates as u

class Response(io.BytesIO):
    def geturl(self):return 'https://example.org/release'

class UpdateTest(unittest.TestCase):
    def test_fallback(self):
        key=SigningKey.generate();blob=b'local fixture';size=len(blob);v='9.2.1'
        cfg=dict(repository='test/desk',public_key=key.verify_key.encode().hex(),mirrors=['https://example.org/{url}'])
        sha=hashlib.sha256(blob).hexdigest()
        sig=key.sign(u.payload(cfg['repository'],v,size,sha)).signature.hex()
        info=dict(version=v,size=size,sha256=sha,signature=sig)
        calls=[];progress=[]
        with tempfile.TemporaryDirectory() as tmp,patch.object(u,'HOME',Path(tmp)),patch.object(u,'urlopen',side_effect=[OSError(),Response(json.dumps(info).encode()),OSError(),Response(blob)]):
            self.assertEqual(u.check(cfg,calls.append),info)
            exe,prof=u.download(cfg,info,calls.append,progress.append)
            self.assertEqual(exe.read_bytes(),blob);self.assertIsNone(prof)
            self.assertEqual(progress[-1],100);self.assertEqual(len(calls),4)
        info['version']='9.2.2'
        with patch.object(u,'urlopen',side_effect=lambda *a,**k:Response(json.dumps(info).encode())):
            self.assertRaises(RuntimeError,u.check,cfg,calls.append)

if __name__=='__main__':unittest.main()
