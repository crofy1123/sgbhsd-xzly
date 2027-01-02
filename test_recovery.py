import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import ice_auto as a
import recovery as r

B=(187,21,85,0,12);G=(140,70,146,68,31);S=(176,7,66,0,2);F=(199,10,46,0,3)

class Adaptive(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory();self.addCleanup(t.cleanup)
        self.path=Path(t.name)/'ice_recovery.bin'
        self.book=r.RecoveryBook(self.path)
        self.grid=[G,S,F,B,S,S,B,B,B]

    def read(self,box=(545,794,131,131),anchors=((567,816),),overrides=None):
        samples={(567+43*(k%3)+d,816+43*(k//3)-d):f for k,f in enumerate(self.grid) for d in (0,2)}
        # 实测 131 像素宽的外框与 43 像素格距取整后相差 1 像素。
        samples.update({(round(545+(k%3+.5)*131/3),round(794+(k//3+.5)*131/3)):f for k,f in enumerate(self.grid)})
        samples.update(overrides or {})
        return r.reconstruct(box,603,859,anchors,lambda x,y:samples.get((x,y),S),a.tile_kind,a.grid_shape,self.book,7)

    def test_recovery_message(self):
        for mode in ('snow','missing','clipped','glint','bottom_white'):
            self.assertIn(mode,r.MODE_LABELS)
            self.assertIn(r.MODE_LABELS[mode],r.message(1,dict(mode=mode,score=96)))
        self.assertIn('future_mode',r.message(2,dict(mode='future_mode',score=95)))
        self.assertIn('未命名',r.message(1,{}))

    def test_blue_snow(self):
        for dx in (-1,1):
            for dy in (-1,1):
                anchor=(611+43*dx,859+43*dy);pts={}
                for x,y in [(611,859),(603,860)]:
                    pts[x,y]=pts[x-dx*43,y-dy*43]=(201,13,78,0,7)
                    pts[x+dx*43,y+dy*43]=G
                    pts[x+dx*43,y-dy*43]=F
                def read():return r.blue_snow((545,797,131,127),603,860,[anchor],lambda x,y:pts.get((x,y),S),a.tile_kind,self.book,7)
                hit=read();self.assertEqual(hit[2],[(1+dx,1+dy)])
                self.assertEqual(set(hit[1]),{(1,1),(1-dx,1-dy),(1+dx,1+dy)})
                for f in (B,G,None,(232,11,30,0,6)):
                    with patch.dict(pts,{(603+dx*43,860-dy*43):f}):self.assertIsNone(read())
                with patch.dict(pts,{(611,859):S}):self.assertIsNone(read())
                for event in (1,2):self.book.record(7,hit[3]['pattern'],r.code((dx,dy,event)),False)
                with self.assertRaises(ValueError):read()

    def test_white_tip(self):
        pts={(655+43*j+d,903+43*j-d):f for d in (0,2) for j,f in enumerate(
            [(235,8,24,0,4) if d else (234,9,26,0,5),(234,9,26,0,5),G],-2)}
        def read():return r.white_tip((588,837,88,87),603,870,(655,903),
            lambda x,y:pts.get((x,y),S),a.tile_kind,[])
        self.assertEqual(read()[:3],((548,796,129,129),[(0,0),(1,1),(2,2)],[(2,2)]))
        for pt,f in [((569,817),S),((571,815),S),((612,817),B),((655,903),S),((657,858),G)]:
            with patch.dict(pts,{pt:f}):self.assertIsNone(read())

    def test_bottom_white(self):
        pts={(610+d,859+43*j-d):f for d in (0,-2) for j,f in enumerate(
            [(232,10,29,0,5),G,(231,11,30,0,5)],-1)}
        def read(anchors=((610,856),)):
            return r.white_column((588,811,45,113),603,868,anchors,
                lambda x,y:pts.get((x,y),S),a.tile_kind,self.book,7)
        hit=read()
        self.assertEqual(hit[:3],((589,795,43,129),[(0,0),(0,1),(0,2)],[(0,1)]))
        for anchors in ([],[(610,850)],[(610,856),(610,899)]):self.assertIsNone(read(anchors))
        for pos,f in [((610,816),S),((608,904),B),((610,859),B),((653,859),B),
                      ((565,861),G),((610,773),B),((608,947),B),((610,945),None)]:
            with patch.dict(pts,{pos:f}):self.assertIsNone(read())
        for event in (1,2):self.book.record(7,hit[3]['pattern'],event,False)
        with self.assertRaises(ValueError):read()

    def test_glint(self):
        for side in (0,1):
            anchors=[(102+43*side,833),(145-43*side,876)]
            pts={(x+d,y-d):G for x,y in anchors for d in (0,2,-2)}
            x=anchors[0][0]
            for d in (0,2,-2):pts[x+d,876-d]=(175,16,60,0,6)
            def read(edge=True):return r.diagonal_glint((79,811,87,87),121,854,anchors[::-1],lambda i,j:pts.get((i,j),S),a.tile_kind,lambda i,j:edge)
            self.assertEqual(read()[1],[(side,0),(1-side,1)])
            self.assertIsNone(read(False))
            for f in (B,G,None,(175,21,60,0,6)):
                pts[x+2,874]=f;self.assertIsNone(read())

    def test_snow(self):
        self.assertEqual(self.read()[1],[(0,0),(0,1),(0,2),(1,2),(2,2)])
        self.assertIsNone(self.read(overrides={(655,814):B}))
        self.assertIsNone(self.read(overrides={(610,773):G}))
        self.assertIsNone(self.read(anchors=((567,816),)*2))
        self.grid[2]=B;self.assertIsNone(self.read())

    def test_missing_and_clipped(self):
        self.assertIsNone(self.read(None))
        self.grid[7]=G
        self.assertEqual(self.read(None,((567,816),(610,902)))[3]['mode'],'missing')
        self.assertEqual(self.read((546,824,130,100),((610,902),(567,816)))[3]['mode'],'clipped')
        self.assertIsNone(self.read(None,((567,816),(610,902)),{(567,859):None}))

    def test_feedback(self):
        p=dict(cells=[(0,0),(1,0)],recovery=dict(pattern=1,mode='clipped'))
        old=[[0]*8 for _ in range(8)];new=[row[:] for row in old];new[0][:2]=[1,1]
        vision=SimpleNamespace(key=7,recovery=self.book)
        def feedback(board):a.recovery_feedback(vision,(old,[p],None),p,(board,[p]*3,None),(new,{}))
        feedback(old);self.assertFalse(self.path.exists())
        feedback(new);feedback(new);self.assertEqual(len(self.book.rows),1)
        self.assertEqual(r.RecoveryBook(self.path).score(7,1),97)
        self.assertEqual(self.book.score(8,1),96)
        old[1][1]=1;feedback(new);self.assertEqual(len(self.book.rows),1)
        old[1][1]=0;bad=[row[:] for row in new];bad[1][0]=1;feedback(bad)
        self.assertEqual(self.book.score(7,1),93)

    def test_block_and_corruption(self):
        k=self.read()[3]['pattern']
        for event in (1,2):self.book.record(7,k,event,False)
        with self.assertRaises(ValueError):self.read()
        self.path.write_bytes(b'x')
        with self.assertRaises(SystemExit):r.RecoveryBook(self.path)
        self.assertEqual(self.path.read_bytes(),b'x')

    def test_rollover(self):
        with patch.object(r,'LIMIT',2):
            for i in range(3):self.book.record(7,5,i,True)
            self.assertEqual([x[2] for x in r.RecoveryBook(self.path).rows],[1,2])

    def test_stability(self):
        p=dict(box=(545,794,131,131),cells=[(0,0)],src=(1,1),gems=[(0,0)],recovery=self.read()[3])
        st=([[0]],[p],(0,0,8,8));changed=(st[0],[dict(p,gems=[])],st[2])
        self.assertFalse(a.same_view(st,changed))
        desktop=SimpleNamespace(capture=lambda:None)
        with patch.object(a,'recognize',side_effect=[st,changed,st,st,st,st]) as rec,patch.object(a,'reward_colors',return_value=False),patch.object(a.time,'sleep'):
            self.assertIs(a.stable(desktop),st);self.assertEqual(rec.call_count,6)
