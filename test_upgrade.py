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
    def test_mixed_elbow_jewels(self):
        from itertools import combinations
        from ice_auto import snow_corner_elbow
        cells={(0,0),(0,1),(0,2),(1,2),(2,2)}
        for n in (2,3):
            for gems in combinations(cells,n):
                ice=cells-set(gems)
                grid=[(188,41,173,68,23) if (u,v) in gems else BLUE if (u,v) in ice else SNOW for v in range(3) for u in range(3)]
                plain=list(ice)+[(2,0)]
                self.assertEqual(set(snow_corner_elbow(grid,plain,gems)),ice)
                grid[2]=BLUE
                self.assertIsNone(snow_corner_elbow(grid,plain,gems))

    def test_three_gem_snow_corner(self):
        from ice_auto import snow_corner_elbow
        for x in (0,2):
            for y in (0,2):
                gems=[(x,1),(x,y),(1,y)]
                ice=[(x,2-y),(2-x,y)]
                grid=[(159,62,153,66,30) if (u,v) in gems else BLUE if (u,v) in ice else SNOW for v in range(3) for u in range(3)]
                def read():return snow_corner_elbow(grid,ice+[(2-x,2-y)],gems)
                self.assertEqual(set(read()),set(ice))
                for i,old in enumerate(grid):
                    grid[i]=BLUE if old==SNOW else SNOW
                    self.assertIsNone(read());grid[i]=old

    def test_large_elbow_snow_corner(self):
        from ice_auto import snow_corner_elbow
        g=[(187,42,174,68,23),(200,7,46,0,2),(199,10,47,0,3),(186,21,86,0,11),(177,7,66,0,2),(175,8,67,0,2),(187,21,85,0,12),(187,21,85,0,12),(158,62,154,67,31)]
        ice=[(0,1),(0,2),(1,2)];gems=[(0,0),(2,2)]
        def read():return snow_corner_elbow(g,ice+[(2,0)],gems)
        self.assertEqual(read(),ice)
        for i in range(9):
            old=g[i];g[i]=BLUE if i in (1,2,4,5) else SNOW
            self.assertIsNone(read());g[i]=old

    def test_gem_side_t(self):
        from ice_auto import gem_side_t
        for s in (0,1):
            pts=[(345+43*s,y) for y in (812,855,898)]+[(388-43*s,855)]
            g=(161,67,146,59,28)
            pixels={(x+d,y-d):g for x,y in pts for d in (0,2)}
            def read(a):return gem_side_t((322,797,88,120),362,867,a,lambda x,y:pixels.get((x,y),SNOW),[])
            self.assertEqual(set(read(pts[::-1])[1]),{(s,0),(s,1),(s,2),(1-s,1)})
            self.assertIsNone(read(pts[:3]+pts[:1]))
            pixels[390-43*s,810]=(234,10,25,0,7)
            self.assertIsNone(read(pts))

    def test_vertical_l_edges(self):
        from ice_auto import vertical_l_rect
        for u in (0,1):
            for v in (0,2):
                b=(322,789,88,129);pt=(344+44*u,813+43*v)
                self.assertEqual(vertical_l_rect(b,362,856,pt,u,v),b)
                for bad in [(322,789,88,108),(322,789,96,129),(322,801,88,129)]:
                    self.assertEqual(vertical_l_rect(bad,362,856,pt,u,v),(319,792,86,129))
                self.assertEqual(vertical_l_rect(b,362,856,pt,1-u,v),(319,792,86,129))

    def test_full_elbow_edges(self):
        from ice_auto import full_elbow_rect
        b=(301,789,131,129); pts=[(410,813),(367,898),(410,899)]
        def read(a):return full_elbow_rect(362,854,[b],a,[(2,0),(1,2),(2,2)])
        self.assertEqual(read(pts[::-1]),b)
        self.assertEqual(read(pts[:2]+[(410,813)]),(298,790,129,129))

    def test_shifted_center_diagonal(self):
        from ice_auto import shifted_diagonal
        pts={(611+d+43*k,856-d-43*k):((161,66,145,58,28) if not k else (234,9,26,0,5)) for k in (-1,0,1) for d in (0,-2)}
        def read():return shifted_diagonal((545,832,87,86),603,854,(610.7,856.2),lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read()[1:],([(2,0),(1,1),(0,2)],[(1,1)]))
        pts[652,815]=SNOW
        self.assertIsNone(read())
        pts[652,815]=pts[654,813];pts[568,813]=pts[654,813]
        self.assertIsNone(read())

    def test_vertical_pair_elbow(self):
        from ice_auto import white_gem_grid23
        for side in (0,1):
            for end in (0,2):
                x=588+43*side
                pts={(x+d,y-d):(165,73,147,63,26) for d in (0,2) for y in (853,896)}
                for d in (0,2):
                    pts[x+d,810-d]=pts[1219-x+d,810+43*end-d]=(234,10,25,0,7)
                def read(second=(x+1.6,855)):
                    return white_gem_grid23((566,806,88,112),603,862,(x+.8,896.4),lambda a,b:pts.get((a,b),SNOW),[],second)
                hit=read();self.assertEqual(hit[2],[(side,1),(side,2)])
                self.assertEqual(set(hit[1]),{(side,0),(side,1),(side,2),(1-side,end)})
                self.assertIsNone(read((x,896)))
                pts[x+2,808]=SNOW;self.assertIsNone(read())

    def test_two_gem_rectangle(self):
        from ice_auto import white_gem_grid23
        ice=(234,10,25,0,6);gem=(165,71,141,57,26)
        for y,h,ty in [(806,112,862),(824,95,872)]:
            pts={(588+43*u+d,y+h-108+43*v-d):gem if v==1 else ice for u in range(2) for v in range(3) for d in (0,2)}
            def read(second=(589,856)):
                return white_gem_grid23((566,y,88,h),603,ty,(632,855),lambda x,y:pts.get((x,y),SNOW),[],second)
            self.assertEqual(read(),((567,y+h-129,86,129),[(i%2,i//2) for i in range(6)],[(0,1),(1,1)]))
            self.assertIsNone(read((632,855)))
            for xy in [(588,y+h-108),(633,y+h-24),(545,y+h-65),(631,y+h+21)]:
                old=pts.get(xy,SNOW);pts[xy]=BLUE if old==SNOW else SNOW
                self.assertIsNone(read());pts[xy]=old

    def test_white_gem_grid23(self):
        from ice_auto import white_gem_grid23
        for u in (0,1):
            cells=[(u,0),(0,1),(1,1),(1-u,2)]
            pts={(588+43*i+d,810+43*j-d):((198,53,151,63,18) if j==0 else (234,10,25,0,6)) for i,j in cells for d in (0,2)}
            def read(ty=866):return white_gem_grid23((566,798,88,120),603,ty,(588+43*u,811),lambda x,y:pts.get((x,y),SNOW),[])
            for ty in (858,866,875):self.assertEqual(read(ty),((567,789,86,129),cells,[(u,0)]))
            for xy in [(545,853),(674,853),(588,767),(631,939),(590,851),(588+43*u,810)]:
                old=pts.get(xy,SNOW);pts[xy]=BLUE if old==SNOW else SNOW
                self.assertIsNone(read());pts[xy]=old

    def test_white_gem_four(self):
        from ice_auto import white_gem_four
        ice=(234,10,25,0,6); gem=(196,54,154,64,20)
        pts={(610+d,788+i*43-d):gem if i==1 else ice for i in range(4) for d in (0,2)}
        def read():return white_gem_four((588,786,45,153),603,862,(610,832),lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read(),((589,767,43,172),[(0,i) for i in range(4)],[(0,1)]))
        for xy in [(610,745),(610,960),(567,831),(653,874),(612,872),(610,831)]:
            old=pts.get(xy,SNOW);pts[xy]=ice if old==SNOW else SNOW
            self.assertIsNone(read());pts[xy]=old

    def test_blue_pair_snow_spot(self):
        from ice_auto import blue_gem_pair
        pts={(101+d,877-d):(186,42,172,67,30) for d in (0,3)}
        pts.update({(144+d,834-d):BLUE for d in (0,3)})
        pts[144,877]=(175,17,61,0,6);pts[147,874]=(176,16,60,0,6)
        def read():return blue_gem_pair((79,835,62,63),121,858,(101,877),lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read()[1:],([(1,0),(0,1)],[(0,1)]))
        for f in (BLUE,None,SNOW,(175,17,61,5,6),(175,17,61,0,10)):
            pts[147,874]=f
            self.assertIsNone(read())

    def test_blue_stem_t(self):
        from ice_auto import blue_stem_t
        pts={(x+d,833-d):BLUE for d in (0,2) for x in (568,611,654)}
        for d in (0,2):
            pts[611+d,876-d]=(162,44,191,83,24)
            pts[611+d,919-d]=(146,17,88,0,4)
        def read():return blue_stem_t((588,837,56,62),603,868,(611,876),lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read()[1:],([(0,0),(1,0),(2,0),(1,1)],[(1,1)]))
        for k in ((568,833),(656,831),(568,876),(697,833),(611,919),(611,876)):
            old=pts.get(k,SNOW);pts[k]=SNOW if k[1] in (833,831) and k[0]!=697 else BLUE
            self.assertIsNone(read());pts[k]=old

    def test_blue_gem_column2(self):
        from ice_auto import blue_gem_column2
        for row in (0,1):
            top=812;ay=833+43*row
            pts={(610+d,(876 if row==0 else 833)-d):BLUE for d in (0,2)}
            pts[610,ay]=(186,39,158,63,21);pts[612,ay-2]=(187,39,160,62,19)
            box=(588,top if row==0 else top+22,45,64)
            def read():return blue_gem_column2(box,603,855,(610,ay),lambda x,y:pts.get((x,y),SNOW),[])
            self.assertEqual(read()[1:],([(0,0),(0,1)],[(0,row)]))
            pts[653,833]=BLUE
            self.assertIsNone(read())
            pts[653,833]=SNOW;pts[612,(876 if row==0 else 833)-2]=SNOW
            self.assertIsNone(read())

    def test_blue_corner_three(self):
        from ice_auto import blue_corner_three
        for u in (0,1):
            x=589+43*u
            pts={(x+d,877-d):(158,59,151,61,28) for d in (0,2)}
            for d in (0,2):
                pts[x+d,834-d]=pts[1221-x+d,877-d]=(187,21,85,0,10)
            def read():return blue_corner_three((566,835,88,63),603,868,(x,877),lambda i,j:pts.get((i,j),SNOW),[])
            self.assertEqual(read()[1:],([(u,0),(0,1),(1,1)],[(u,1)]))
            pts[1221-x,834]=BLUE
            self.assertIsNone(read())
            pts[1221-x,834]=SNOW;pts[x+2,832]=SNOW
            self.assertIsNone(read())

    def test_blue_gem_pair(self):
        from ice_auto import blue_gem_pair
        for dx in (-43,43):
            for dy in (-43,43):
                ax=589 if dx>0 else 617
                ay=876 if dy<0 else 832
                box=(ax-(23 if dx>0 else 39),ay-(39 if dy<0 else 22),62,61)
                pts={(ax+d,ay-d):(163,46,190,82,22) for d in (0,3)}
                pts.update({(ax+dx+d,ay+dy-d):BLUE for d in (0,3)})
                def read():return blue_gem_pair(box,603,ay,(ax,ay),lambda a,b:pts.get((a,b),SNOW),[])
                result=read();self.assertEqual(result[2],[(int(dx<0),int(dy<0))]);self.assertIn(result[2][0],result[1])
                for xy in [(ax,ay+dy),(ax+dx,ay),(ax+dx,ay-dy),(ax+dx+3,ay+dy-3)]:
                    old=pts.get(xy,SNOW);pts[xy]=SNOW if old==BLUE else BLUE
                    self.assertIsNone(read());pts[xy]=old

    def test_missing_blue_column(self):
        from ice_auto import missing_blue_column
        pts={(123+d,855+43*v-d):((160,63,149,61,26) if v in (0,1) else (200,13,77,0,8)) for v in range(-2,3) for d in (0,-2)}
        def read(local,anchors=((123,898),(123,855))):
            return missing_blue_column(121,866,local,anchors,lambda x,y:pts.get((x,y),SNOW),[])
        self.assertEqual(read([])[2],[(0,2),(0,3)])
        self.assertEqual(read([(0,753,145,227)])[0],(102,748,43,215))
        self.assertIsNone(read([(79,789,86,129)]))
        self.assertIsNone(read([],[(123,855)]*2))
        pts[166,855]=BLUE
        self.assertIsNone(read([]))
        pts[166,855]=SNOW;pts[121,771]=SNOW
        self.assertIsNone(read([]))

    def test_column5_real_edges(self):
        from ice_auto import column5_rect
        anchors=[(367,y) for y in (768,811,897,940)]
        raw=(344,747,45,214)
        def read(box,points=anchors):return column5_rect(362,854,[box],points)
        self.assertEqual(read(raw),(344,747,45,215))
        for b in [(344,747,70,214),(344,747,45,172),(344,762,45,214),(330,747,45,214)]:
            self.assertEqual(read(b),(341,747,43,215))
        self.assertEqual(read(raw,anchors+[(380,854)]),(341,747,43,215))

    def test_middle_gem_diagonal(self):
        rows=[[(234,11,25,0,8),(208,4,38,0,1),(207,2,39,0,1),(192,4,51,0,2),(180,80,122,50,24),(195,6,49,0,2),(178,7,59,0,2),(177,6,61,0,2),(234,11,26,0,8)],
              [(237,14,22,0,8),(209,4,38,0,1),(207,2,39,0,1),(193,3,50,0,2),(186,86,115,49,23),(196,5,48,0,2),(179,7,58,0,2),(178,6,60,0,2),(237,13,22,0,8)]]
        for mirror in (False,True):
            pts={(319+43*(2-i%3 if mirror else i%3)+d,809+43*(i//3)-d):f for d,row in zip((0,3),rows) for i,f in enumerate(row)}
            def read(anchor=(366,854)):
                return recover_grid((292 if mirror else 344,832,88,85),362,864,lambda x,y:pts.get((x,y),SNOW),[],anchor)
            cells=[(2,0),(1,1),(0,2)] if mirror else [(0,0),(1,1),(2,2)]
            self.assertEqual(read(),((298,788,129,129),cells,[(1,1)]))
            self.assertIsNone(read((385,854)))
            for xy,f in [((362,809),BLUE),((365,849),SNOW),((405 if mirror else 319,809),SNOW)]:
                old=pts[xy];pts[xy]=f
                self.assertIsNone(read());pts[xy]=old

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
            for cls,name,limit,record in [(LiveMemory,'ice_live.bin',8192,(1,1,0,0,0,0)),
                    (GripBook,'ice_grips.bin',8192,(1,0,0,1)),
                    (VisualMemory,'ice_vision.bin',32768,(1,2,1,*BLUE))]:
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
