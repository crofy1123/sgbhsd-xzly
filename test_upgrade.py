import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from ice_auto import LiveMemory, GripBook, VisualMemory, Checkpoint, grid_shape, recover_grid
from baseline import FORMATS
from test_blue_side_t import BlueSideTTest as Side
from test_white_rectangle import WhiteRectangleTest as Rectangle
from test_white_elbow import WhiteElbowTest as Elbow

SNOW=(164,6,80,0,3)
BLUE=(186,22,86,0,13)

class Upgrade(unittest.TestCase):
    def test_snow_diagonal_bottom(self):
        for cells in ([(2,0),(1,1),(0,2)],[(0,0),(1,1),(2,2)]):
            pts={(560+43*u+d,810+43*v-d):(234+d,11,25,0,7) for u,v in cells for d in (0,3)}
            pts[603,939]=(140,12,93,0,4)
            def read():return recover_grid((540,805,128,113),603,868,lambda x,y:pts.get((x,y),SNOW),[])
            self.assertEqual(read(),((539,789,129,129),cells,[]))
            for f in [BLUE,(234,11,25,0,7),(167,74,144,61,27)]:
                pts[603,939]=f
                self.assertIsNone(read())
            pts[603,939]=SNOW
            for d in (0,3):pts[603+d,810-d]=(234,11,25,0,7)
            hit=read()
            self.assertTrue(hit is None or (1,0) in hit[1])

    def test_top_clipping(self):
        from ice_auto import clipped_top_only,unchanged_tray
        p=dict(cells=[(0,0),(1,0),(2,0),(1,1)],box=(538,811,129,86),src=(1503,1187),gems=[])
        q=dict(p,box=(538,816,129,86),src=(1503,1188))
        bd=[[0]*8 for _ in range(8)]
        old=(bd,[p],(940,406,676,680))
        box=(940,427,676,659)
        new=(bd,[q],box)
        self.assertFalse(unchanged_tray(new,old))
        self.assertTrue(clipped_top_only(new,old))
        for b in [(940,427,676,680),(950,427,676,659),(940,440,676,646),(940,427,666,659)]:
            self.assertFalse(clipped_top_only((bd,[q],b),old))
        for change in [dict(src=(1503,1192)),dict(gems=[(1,0)]),dict(cells=p['cells'][:-1]),dict(box=(308,816,129,86))]:
            self.assertFalse(clipped_top_only((bd,[dict(q,**change)],box),old))
        self.assertFalse(clipped_top_only(([[1]*8]+bd[1:],[q],box),old))

    def test_single_diagonal_missing_component(self):
        import cv2, json
        from unittest.mock import patch
        from ice_auto import recognize
        root=Path(__file__).parent/'fix-2.4.11'
        frame=root/'ice_diagnostics/frame2.jpg'
        if not frame.exists():self.skipTest('本地诊断图未随代码分发')
        original=cv2.connectedComponentsWithStats
        def omit(mask,*args,**kw):
            if mask.shape==(217,222):mask=mask*0
            return original(mask,*args,**kw)
        with patch.object(cv2,'connectedComponentsWithStats',omit):
            st=recognize(cv2.imread(str(frame)))
        self.assertEqual([p['cells'] for p in st[1]],[[(0,0),(1,1),(2,2)]])
        self.assertEqual(st[1][0]['gems'],[(2,2)])
        cp=Checkpoint(root/'ice_checkpoint.json')
        cp.data=json.loads(cp.path.read_text(encoding='utf8'))
        self.assertEqual(cp.classify(st),'applied')

    def test_grip_level90(self):
        from ice_auto import grip_inside
        p=dict(box=(319,811,88,87),w=2,h=2,cells=[(1,0),(0,1),(1,1)])
        box=(940,406,676,680)
        self.assertTrue(grip_inside(box,p,(1,0),(1300,1187)))
        self.assertFalse(grip_inside(box,p,(0,0),(1259,1187)))
        for pt in [(943,931),(902,936),(943,936),(1259,1228)]:
            self.assertFalse(grip_inside(box,p,(1,0),pt))

    def test_level90_replay(self):
        import cv2
        from ice_auto import recognize,grip_inside
        path=Path(__file__).parent/'fix-2.4.10/ice_diagnostics/frame2.jpg'
        if not path.exists():self.skipTest('本地诊断图未随代码分发')
        _,pieces,box=recognize(cv2.imread(str(path)))
        self.assertEqual([p['src'] for p in pieces],[(288,620),(451,636)])
        for p in pieces:
            for cell,pt in p['points'].items():
                self.assertTrue(grip_inside(box,p,cell,pt))

    def test_white_zigzag_snow(self):
        grids=[[(202,6,43,0,2),(234,11,26,0,8),(171,76,139,59,26),(234,11,26,0,7),(234,10,26,0,7),(154,8,85,0,4)],
               [(203,6,42,0,2),(237,12,22,0,7),(179,86,125,55,25),(237,12,22,0,7),(236,12,22,0,7),(155,7,83,0,3)]]
        pts={(581+43*(i%2)+d,810+43*(i//2)-d):f for d,g in zip((0,3),grids) for i,f in enumerate(g)}
        pts[581,767]=(201,14,52,0,4);pts[624,939]=(143,18,89,0,4);pts[667,767]=(221,8,28,0,3)
        def read():return recover_grid((561,807,87,111),603,862,lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read(),((560,789,86,129),[(1,0),(0,1),(1,1),(0,2)],[(0,1)]))
        for xy in [(581,767),(538,853),(581,810),(584,850)]:
            old=pts.get(xy,SNOW);pts[xy]=BLUE
            self.assertIsNone(read());pts[xy]=old

    def test_gem_L_outer_corners(self):
        grids=[[(166,51,189,75,26),(142,73,145,67,32),BLUE,SNOW,SNOW,(186,22,86,0,13)],
               [(173,55,172,67,28),(151,77,134,57,36),(183,22,89,0,17),SNOW,SNOW,(183,22,89,0,16)]]
        pts={(78+43*(i%3)+d,832+43*(i//3)-d):f for d,g in zip((0,3),grids) for i,f in enumerate(g)}
        pts[35,789]=(194,13,50,0,4);pts[35,918]=(128,26,104,0,5)
        def read():return recover_grid((57,810,129,66),121,854,lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read()[1:],([(0,0),(1,0),(2,0),(2,1)],[(0,0),(1,0)]))
        for xy in [(35,918),(35,832),(121,875)]:
            old=pts.get(xy,SNOW);pts[xy]=BLUE
            self.assertIsNone(read());pts[xy]=old

    def test_bottom_control(self):
        from ice_auto import filter_tray_controls
        card=(362,853,44,42)
        for h in (30,49,77):
            btn=(0,958,120,h)
            self.assertEqual(filter_tray_controls([btn,card]),[card])
            self.assertEqual(filter_tray_controls([btn]),[btn])
        for b in [(0,810,120,77),(57,958,129,77),(0,958,120,130),(13,747,215,215)]:
            self.assertEqual(filter_tray_controls([b,card]),[b,card])
        self.assertEqual(filter_tray_controls([btn,(362,940,44,42)]),[btn,(362,940,44,42)])

    def test_side_t_snow(self):
        grids=[[(201,6,44,0,2),(233,10,27,0,6),(233,10,27,0,6),(233,10,27,0,6),(155,7,84,0,2),(233,10,27,0,6)],
               [(203,6,43,0,2),(236,11,24,0,7),(235,10,24,0,6),(235,11,24,0,6),(156,8,83,0,3),(235,10,24,0,6)]]
        points={(581+43*(i%2)+d,812+43*(i//2)-d):f for d,g in zip((0,3),grids) for i,f in enumerate(g)}
        points[581,769]=(203,15,50,0,4)
        points[667,769]=(220,10,28,0,3)
        def read(ty):return recover_grid((561,807,87,113),603,ty,lambda x,y:points.get((x,y),SNOW),[])
        for ty in (864,869):self.assertEqual(read(ty)[1],[(1,0),(0,1),(1,1),(1,2)])
        points[581,769]=BLUE
        self.assertIsNone(read(869))
        points[581,769]=SNOW
        points[581,812]=grids[0][1]
        self.assertIsNone(read(869))

    def test_remaining_rectangle_checkpoint(self):
        one=[(0,0)]; corner=[(0,0),(1,0),(1,1)]; bar=[(0,0),(0,1)]
        board=[[0]*8 for _ in range(8)];after=[r[:] for r in board];after[0][0]=1
        cp=Checkpoint(Path('unused'))
        cp.data=dict(phase='sent',attempt=1,board=board,predicted=after,index=0,steps=42,
                     pieces=[one,corner,bar],batch=[one,corner,bar],left=[corner,bar])
        rect=dict(cells=[(x,y) for y in range(2) for x in range(3)],box=(539,811,129,86),anchored=True)
        st=(after,[dict(cells=corner,box=(319,815,86,86)),rect],(0,0,723,725))
        self.assertEqual(cp.restore(st,None),(None,43))
        rect['anchored']=False
        self.assertIsNone(cp.classify(st))
        rect.update(anchored=True,box=(57,811,129,86))
        self.assertIsNone(cp.classify(st))

    def test_white_rectangle_snow_ring(self):
        white=(234,10,26,0,7)
        ring=(199,13,52,0,4)
        def sample(x,y):return white if 540<=x<670 and 811<=y<897 else ring
        for ty in (854,858,861):
            hit=recover_grid((540,811,130,86),603,ty,sample,[])
            self.assertEqual(hit[1],[(0,0),(1,0),(2,0),(0,1),(1,1),(2,1)])
        ring=white
        self.assertIsNone(recover_grid((540,811,130,86),603,861,sample,[]))

    def test_gem_diagonal_endpoint(self):
        white=(234,10,25,0,7);gem=(167,72,140,56,25)
        for side in (-1,1):
            for vertical in (-1,1):
                box=(539 if side<0 else 583,832 if vertical>0 else 789,87,86)
                anchor=(603+43*side,853+43*vertical)
                points={(603,853):white,anchor:gem,(603-43*side,853-43*vertical):white}
                def sample(x,y):return next((f for (a,b),f in points.items() if abs(a-x)<=5 and abs(b-y)<=5),SNOW)
                def read(pos):return recover_grid(box,603,853+vertical*12,sample,[],pos)
                hit=read(anchor)
                self.assertEqual(hit[2],[(1+side,1+vertical)])
                self.assertEqual(len(hit[1]),3)
                self.assertIsNone(read((603,853)))
                points.pop((603-43*side,853-43*vertical))
                self.assertIsNone(read(anchor))

    def test_clipped_white_diagonal(self):
        white=(234,10,25,0,7)
        for side in (-1,1):
            for vertical in (-1,1):
                box=(57 if side<0 else 100,832 if vertical>0 else 789,87,86)
                centers={(121+side*i,853+vertical*i) for i in (-43,0,43)}
                def sample(x,y):
                    return white if any(abs(x-a)<=5 and abs(y-b)<=5 for a,b in centers) else SNOW
                for ty in (854,865):
                    hit=recover_grid(box,121,ty,sample,[])
                    self.assertEqual(hit[1],[(0,0),(1,1),(2,2)] if side==vertical else [(2,0),(1,1),(0,2)])
                centers.remove((121-side*43,853-vertical*43))
                self.assertIsNone(recover_grid(box,121,865,sample,[]))
        self.assertIsNone(recover_grid((78,811,86,86),121,854,lambda x,y:SNOW,[]))

    def test_resume_conflict(self):
        import ice_auto as ia
        from unittest.mock import Mock,patch
        from types import SimpleNamespace
        st=([[1]], [{'cells':[(0,0)],'src':(i,1)} for i in range(3)],(0,0,8,8))
        other=([[0]],st[1],st[2])
        with TemporaryDirectory() as folder, patch.object(ia.time,'sleep'), patch.object(ia,'stable') as read:
            cp=Checkpoint(Path(folder)/'cp.json');cp.path.write_bytes(b'{"board":[[0]]}')
            cp.data={'board':[[0]]};cp.classify=Mock(return_value=None);cp.fault=Mock()
            desk=Mock(reward_pending=False,hwnd=42,vision=None);desk.u.GetForegroundWindow.return_value=42
            args=SimpleNamespace(confirm_board=Mock(return_value=False))
            read.side_effect=[st]*3
            with self.assertRaises(SystemExit):ia.resume_read(desk,cp,args)
            args.confirm_board.return_value=True
            read.side_effect=[st]*3+[other]
            with self.assertRaises(SystemExit):ia.resume_read(desk,cp,args)
            self.assertTrue(cp.data);self.assertFalse(list(Path(folder).glob('*.bak')))
            read.side_effect=[st]*4
            self.assertEqual(ia.resume_read(desk,cp,args),(st,False))
            self.assertEqual(next(Path(folder).glob('*.bak')).read_bytes(),cp.path.read_bytes())

    def test_real_grids(self):
        self.assertEqual(grid_shape(Side.grid,2,3),(Side.cells,Side.jewels))
        self.assertEqual(grid_shape(Rectangle.grid,2,3),([(u,v) for v in range(3) for u in range(2)],Rectangle.jewels))
        grid=[Elbow.grid[i] for i in (6,7,8,11,12,13,16,17,18)]
        self.assertEqual(grid_shape(grid,3,3),([(0,0),(1,0),(2,0),(0,1),(0,2)],Elbow.jewels))

    def test_clipped_z_and_outer_noise(self):
        cells=[(0,0),(1,0),(1,1),(2,1)]
        points={(57+43*u+21,811+43*v+21) for u,v in cells}
        def sample(x,y):
            return BLUE if any(abs(x-i)<=5 and abs(y-j)<=5 for i,j in points) else SNOW
        box=(57,831,129,66)
        self.assertEqual(recover_grid(box,121,864,sample,[]),((57,811,129,86),cells,[]))
        points.add((35,832))
        self.assertIsNone(recover_grid(box,121,864,sample,[]))

    def test_all_grid_dimensions(self):
        for w in range(1,6):
            for h in range(1,6):
                if w*h==1:
                    continue
                left,top=121-43*w//2,854-43*h//2
                cells=[(u,v) for v in range(h) for u in range(w) if u==0 or v==h-1]
                pts=[(left+21+43*u,top+21+43*v) for u,v in cells]
                def sample(x,y):
                    return BLUE if any(max(abs(x-a),abs(y-b))<=5 for a,b in pts) else SNOW
                rect=(left,top,43*w,43*h)
                for dx,dy in ((18,0),(0,18),(18,18)):
                    b=(left+dx,top+dy,43*w-dx,43*h-dy)
                    self.assertEqual(recover_grid(b,121,854,sample,[]),(rect,cells,[]),b)

    def test_conflicting_probes(self):
        def sample(x,y):
            return BLUE if x in (99,142) else SNOW
        self.assertIsNone(recover_grid((78,833,68,43),121,854,sample,[]))

    def test_complete_2x3_rectangle_misaligned_slot(self):
        white=(228,18,33,0,8)
        snow=(174,8,66,0,2)
        def sample(x,y):
            u=round((x-99)/43); v=round((y-823)/43)
            if (0<=u<2 and 0<=v<3 and abs(x-(99+43*u))<=21 and abs(y-(823+43*v))<=21):
                return white
            return snow
        audit=[]
        hit=recover_grid((78,791,87,133),121,866,sample,audit)
        self.assertEqual(hit,((78,802,86,129),
                              [(0,0),(1,0),(0,1),(1,1),(0,2),(1,2)],[]))

    def test_uncertain_or_disconnected(self):
        for f in (None,(210,13,50,0,5),(180,25,80,19,5)):
            self.assertIsNone(grid_shape([BLUE,f],2,1))
        self.assertIsNone(grid_shape([BLUE,SNOW,BLUE],3,1))

    def test_legacy_misread_checkpoint_reconciles(self):
        before = [
            [1, 0, 0, 0, 0, 1, 0, 1], [1, 0, 0, 0, 0, 1, 0, 1],
            [0, 0, 1, 0, 0, 1, 1, 0], [0, 1, 1, 1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 0, 1, 0],
        ]
        predicted = [row[:] for row in before]
        predicted[6][3] = predicted[6][4] = 1
        actual = [row[:] for row in before]
        for row in (5, 6, 7):
            actual[row][3] = actual[row][4] = 1
        l4 = [[0, 0], [1, 0], [2, 0], [2, 1]]
        old = [[0, 0], [1, 0]]
        single = [[0, 0]]
        with TemporaryDirectory() as folder:
            cp = Checkpoint(Path(folder) / 'ice_checkpoint.json')
            cp.data = dict(version=1, phase='sent', attempt=1, index=0, board=before,
                           predicted=predicted, pieces=[old, l4, single], batch=[old, l4, single],
                           left=[l4, single], steps=3, key=5942187623341924769,
                           last=0, latest=0, memory='')
            state = (actual, [{'cells': [(0, 0), (1, 0), (2, 0), (2, 1)]},
                              {'cells': [(0, 0), (1, 1)]}], (940, 406, 676, 680))
            self.assertEqual(cp.classify(state), 'misread_applied')
            self.assertEqual(cp.restore(state, None), (None, 4))
            stale = (actual, [{'cells': [(0, 0), (1, 0), (2, 0), (2, 1)]},
                              {'cells': [(0, 0)]}], state[2])
            self.assertIsNone(cp.classify(stale))
            broken = [row[:] for row in actual]
            broken[0][0] = 0
            self.assertIsNone(cp.classify((broken, state[1], state[2])))

    def test_capacity_and_rollover(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            for cls,name,limit,record in [(LiveMemory,'ice_live.bin',2048,(1,1,0,0,0,0)),
                    (GripBook,'ice_grips.bin',2048,(1,0,0,1)),
                    (VisualMemory,'ice_vision.bin',8192,(1,2,1,*BLUE))]:
                path=root/name
                fmt=cls(path).fmt
                self.assertEqual(FORMATS[name],(fmt.size,limit))
                for n in (limit//4,limit):
                    path.write_bytes(fmt.pack(*record)*n)
                    book=cls(path)
                    if cls is LiveMemory:
                        book.key=1; book.store(8,1)
                    elif cls is GripBook:
                        book.remember((1,0,0),False)
                    else:
                        book.select(1)
                        p=dict(samples={(0,0):BLUE},cells=[(0,0)],w=1,h=1)
                        book.record(([[0]],[],None),p,([[1]],[p]*3,None),([[1]],{}))
                    loaded=cls(path)
                    rows=loaded.records if cls is LiveMemory else loaded.rows
                    self.assertEqual(len(rows),min(n+1,limit))
                    self.assertNotEqual(rows[-1],record)
                path.write_bytes(fmt.pack(*record)*(limit+1))
                with self.assertRaises(SystemExit): cls(path)

def load_tests(loader, tests, pattern):
    return loader.loadTestsFromTestCase(Upgrade)
