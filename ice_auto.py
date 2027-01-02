"""雪筑连营 Windows 前台助手。默认只读；--play 才会操作鼠标。
python ice_auto.py --image vm_shots/shot_00.png
python ice_auto.py --play --steps 1
python ice_auto.py --play --steps 500 --retries 3
"""
import argparse
import ctypes
import time
from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from PIL import ImageGrab
import advice as plan
import recovery
from baseline import LIVE_LIMIT, GRIP_LIMIT, VISION_LIMIT


def shapes(ps):
    return Counter(tuple(sorted(p['cells'])) for p in ps)


def valid_shape(cells,w,h):
    # 保留斜连和空心形；不强制套用固定形状名单，也不旋转。
    pts=set(cells)
    if not pts or len(pts)!=len(cells) or not (1<=w<=5 and 1<=h<=5):
        return False
    if {x for x,y in pts}!=set(range(w)) or {y for x,y in pts}!=set(range(h)):
        return False
    todo=[pts.pop()]
    while todo:
        x,y=todo.pop()
        near={(i,j) for i,j in pts if max(abs(x-i),abs(y-j))==1}
        pts-=near
        todo.extend(near)
    return not pts


def tile_features(gray,hsv,gem,x,y):
    region=np.s_[y-11:y+11,x-11:x+11]
    a=gray[region]
    if a.shape!=(22,22):
        return None
    return tuple(round(v) for v in (a.mean(),a.std()*2,hsv[region][:,:,1].mean(),
                100*gem[region].mean(),np.abs(np.diff(a.astype(float),axis=0)).mean()*4))


class VisualMemory:
    # 每个样本仅存关卡、实盘动作编号、标签、5个量化特征；不存图像。
    def __init__(self,path):
        import struct
        self.path=path
        self.fmt=struct.Struct('<QQ6B')
        self.rows=[]
        self.key=None
        self.cache=None
        if path.exists():
            data=path.read_bytes()
            if len(data)>VISION_LIMIT*self.fmt.size or len(data)%self.fmt.size:
                raise SystemExit('视觉样本文件异常，未覆盖')
            self.rows=list(self.fmt.iter_unpack(data))
            if any(r[2]>1 or r[6]>100 for r in self.rows):
                raise SystemExit('视觉样本标签异常，未覆盖')

    def select(self,key):
        if self.key!=key:
            self.key=key
            self.cache=None

    def vote(self,features):
        if self.key is None or features is None:
            return None
        if self.cache is None:
            rows=[r for r in self.rows if r[0]==self.key]
            self.cache=(np.array([r[3:] for r in rows],dtype=float),rows)
        matrix,rows=self.cache
        if not rows:
            return None
        dist=np.sum(((matrix-features)/[8,6,13,15,9])**2,axis=1)
        # 每次真实落子最多一票；附近有反例则弃权。
        ids=np.flatnonzero(dist<=1.5)
        labels={rows[i][2] for i in ids}
        if len(labels)==1 and len({rows[i][1] for i in ids})>=3:
            return next(iter(labels))

    def inspect(self,p,gray,hsv,gem,b,sx,ty=854):
        bx,by,bw,bh=b
        w,h=p['w'],p['h']
        if abs(bx+bw/2-sx)>6 or abs(by+bh/2-ty)>6:
            return
        samples={}; edits=[]
        for v in range(h):
            for u in range(w):
                a=tile_features(gray,hsv,gem,round(bx+(u+.5)*bw/w),round(by+(v+.5)*bh/h))
                z=tile_features(gray,hsv,gem,round(sx+43*(u+.5-w/2)),round(ty+43*(v+.5-h/2)))
                if not a or not z:
                    return
                samples[u,v]=a
                label=self.vote(a)
                if label is None or label==int((u,v) in p['cells']) or self.vote(z)!=label:
                    continue
                # 模型只纠正边界不清的普通格。宝石和独立模板均不覆盖。
                if p.get('anchored') or max(a[3],z[3])>5 or (u,v) in p.get('gems',[]):
                    continue
                if (label==0 and max(a[1],z[1])<=11 and max(a[0],z[0])<220 or
                        label==1 and min(a[1],z[1])>=12 and min(a[0],z[0])>=179):
                    edits.append((u,v))
        p['samples']=samples
        if len(edits)==1:
            cells=sorted(set(p['cells'])^set(edits),key=lambda t:(t[1],t[0]))
            if valid_shape(cells,w,h):
                p.update(cells=cells,n=len(cells),visual_edit=edits[0])

    def record(self,before,p,after,expected):
        # 仅从无消除且完整匹配的棋盘增量取标签，不把模型本身的预测当真值。
        if self.key is None or not p.get('samples') or not matches(after,expected):
            return
        old,new=bits(before[0]),bits(after[0])
        if old & ~new or (new^old).bit_count()!=len(p['cells']):
            return
        added=[(i%8,i//8) for i in range(64) if (new^old)>>i&1]
        x0=min(x for x,y in added); y0=min(y for x,y in added)
        truth={(x-x0,y-y0) for x,y in added}
        if truth!=set(p['cells']) or not valid_shape(truth,p['w'],p['h']):
            return
        import secrets
        event=secrets.randbits(64)
        samples=[(self.key,event,int(cell in truth),*f) for cell,f in p['samples'].items()
                 if all(0<=v<=255 for v in f) and not (cell not in truth and f[3]>5)]
        rows=(self.rows+samples)[-VISION_LIMIT:]
        try:
            atomic(self.path,b''.join(self.fmt.pack(*row) for row in rows))
        except OSError as exc:
            print('视觉学习写入失败，本步跳过',exc,flush=True)
            return
        self.rows=rows
        # 保持本批投票快照，换手时再刷新。
        print('视觉学习：新增',len(samples),'格，本关累计',sum(r[0]==self.key for r in rows),'格',flush=True)


trace_sink=None
trace_session=''

def trace(event,**fields):
    if trace_sink:
        trace_sink('@ICE '+json.dumps(dict(schema=1,session=trace_session,ms=time.time_ns()//1000000,event=event,**fields),ensure_ascii=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),separators=(',',':')))

def snapshot(st):
    if not st:return None
    pieces=[]
    for p in st[1]:
        item={k:p[k] for k in ('cells','box','gems','src','anchored','visual_edit','recovery','ref','means','sds') if k in p}
        item['samples']=[[x,y,*f] for (x,y),f in p.get('samples',{}).items()]
        pieces.append(item)
    return dict(board=st[0],pieces=pieces,box=st[2])

def blue_short_elbow(samples):
    # 5×5 网格中必须有完整横排和相邻行的一个端点，其余位置均为平滑背景。
    if len(samples)!=25 or not all(samples):
        return None
    solid=set()
    for i,(mean,sd,sat,jewel,edge) in enumerate(samples):
        if jewel>4:
            return None
        if 178<=mean<=201 and 13<=sd<=38 and 70<=sat<=102 and edge>=9:
            solid.add((i%5,i//5))
        elif edge>7 or sd>15 or mean>221:
            # 外圈暗色雪地有缓慢明暗变化，但没有冰砖的高频边缘。
            outer=i%5 in (0,4) or i//5 in (0,4)
            if not (outer and mean<165 and sd<=26 and edge<=5 and jewel==0):
                return None
    if len(solid)!=4:
        return None
    for row in (1,2,3):
        bar={(x,row) for x in (1,2,3)}
        if bar<=solid:
            x,y=next(iter(solid-bar))
            if x in (1,3) and abs(y-row)==1 and 1<=y<=3:
                top=min(y,row)
                return top,sorted(((u-1,v-top) for u,v in solid),key=lambda t:(t[1],t[0]))


def blue_diagonal3(grid):
    # 仅接受三块同色蓝冰，雪花虽有纹理但与冰砖的饱和度或亮度不同。
    if len(grid)!=25 or not all(grid):
        return None
    cells=[]; means=[]
    for i,(m,sd,sat,pct,edge) in enumerate(grid):
        u,v=i%5-1,i//5-1
        if pct>4 or m>=221:
            return None
        if 179<=m<=199 and 14<=sd<=34 and 75<=sat<=100 and edge>=9:
            cells.append((u,v)); means.append(m)
        elif sd>25 or edge>14 or (m>=178 and sat>=72 and edge>=8):
            return None
    if cells in ([(0,0),(1,1),(2,2)],[(2,0),(1,1),(0,2)]) and max(means)-min(means)<=7:
        return cells


def white_rectangle6(grid, jewels):
    # 两列三行均需有独立实体证据，不能只凭外框或断点补齐缺角。
    if len(grid)!=6 or not all(grid) or not 2<=len(jewels)<=3:
        return False
    sites={(i%2,i//2) for i in range(6)}
    if len(set(jewels))!=len(jewels) or not set(jewels)<=sites:
        return False
    means=[]
    for i,(m,sd,sat,pct,edge) in enumerate(grid):
        if (i%2,i//2) in jewels:
            if pct<20 or sd<25 or sat<100 or edge<15:
                return False
        elif 224<=m<=245 and 7<=sd<=18 and sat<45 and pct<=4 and 3<=edge<=16:
            means.append(m)
        else:
            return False
    return max(means)-min(means)<=8


def blue_side_T(grid, jewels):
    # 2x3 横向 T（四格）：中排两格均为宝石，同一列上下两块浅蓝冰，另两个角为背景。
    if len(grid)!=6 or not all(grid) or set(jewels)!={(0,1),(1,1)}:
        return None
    for cell in (2,3):
        m,sd,sat,pct,edge=grid[cell]
        if pct<18 or sd<24 or sat<100 or edge<20:
            return None
    hits=[]
    for col in (0,1):
        ice=[grid[col],grid[4+col]]
        if not all(179<=m<=201 and 12<=sd<=38 and 70<=sat<=102 and pct<=8 and edge>=8
                   for m,sd,sat,pct,edge in ice):
            continue
        if abs(ice[0][0]-ice[1][0])>8:
            continue
        gaps=[grid[1-col],grid[5-col]]
        if not all(m<215 and sd<=12 and pct<=4 and edge<=6 for m,sd,sat,pct,edge in gaps):
            continue
        hits.append(col)
    if len(hits)==1:
        col=hits[0]
        return sorted([(col,0),(0,1),(1,1),(col,2)],key=lambda t:(t[1],t[0]))
    return None


def white_column5(grid,gem_rows):
    # 宝石行由连通域给出，必须与逐格纹理一一对应。
    if not 2<=len(gem_rows)<=3 or len(set(gem_rows))!=len(gem_rows) or not set(gem_rows)<=set(range(5)):
        return False
    if len(grid)!=25 or not all(grid):
        return False
    means=[]
    for row in range(5):
        for side in (1,3):
            m,sd,sat,pct,edge=grid[row*5+side]
            if m>220 or sd>12 or pct>4 or edge>6:
                return False
        m,sd,sat,pct,edge=grid[row*5+2]
        if row not in gem_rows:
            if not (219<=m<=245 and 6<=sd<=40 and sat<=45 and pct<=4 and 5<=edge<=16):
                return False
            means.append(m)
        elif pct<20 or sd<25 or sat<100 or edge<15:
            return False
    return max(means)-min(means)<=8


def blue_column5(grid):
    # 轮廓粘连时仅接受五个连续格心，两侧必须都是低纹理背景。
    if len(grid)!=25 or not all(grid):
        return None
    jewels=[]
    for row in range(5):
        for side in (1,3):
            m,sd,sat,pct,edge=grid[row*5+side]
            if m>220 or sd>12 or pct>4 or edge>6:
                return None
        m,sd,sat,pct,edge=grid[row*5+2]
        if pct>=20 and sd>=25 and sat>=110 and edge>=15:
            jewels.append((0,row))
        elif not (193<=m<=206 and 12<=sd<=24 and 74<=sat<=98 and pct<=8 and 7<=edge<=15):
            return None
    return jewels if len(jewels)>=2 else None


def white_elbow(samples,jewels=()):
    # 5x5 采样的内九格需恰好形成一个五格 L，外圈不能再有白冰。
    if len(samples)!=25 or not all(samples):
        return None
    cells=[]; means=[]
    for i,(mean,sd,sat,gem_pct,edge) in enumerate(samples):
        u,v=i%5-1,i//5-1
        if not (0<=u<3 and 0<=v<3):
            if (mean>=221 and sat<45) or (jewels and gem_pct>4):
                return None
            continue
        if (u,v) in jewels:
            if gem_pct<18 or sd<24 or sat<100:
                return None
            cells.append((u,v))
            continue
        if gem_pct>4:
            return None
        if 222<=mean<=245 and 6<=sd<=30 and sat<45 and 3<=edge<=16:
            cells.append((u,v)); means.append(mean)
        elif mean>=218 or sd>12 or edge>6:
            return None
    if len(cells)==5 and len(means)>=2 and max(means)-min(means)<=9:
        for x in (0,2):
            for y in (0,2):
                if set(cells)==({(x,i) for i in range(3)}|{(i,y) for i in range(3)}):
                    return cells


def clipped_elbow(box, sx, ty, samples):
    # 使用日志同款 5x5 采样。轮廓上沿缺失时采样跨过砖缝，方差升高，
    # 但连续蓝色竖边和底边仍各有三个高饱和格，空角则没有。
    x,y,w,h=box
    if not (abs(w-129)<=6 and 99<=h<=115 and abs(x+w/2-sx)<=6
            and abs(y+h/2-ty)<=2 and len(samples)==25 and all(samples)):
        return None
    if any(f[3]>4 for f in samples):
        return None
    for side in (0,2):
        cells=[(u,v) for v in range(3) for u in range(3) if u==side or v==2]
        ice=[samples[5*(v+1)+u+1] for u,v in cells]
        gaps=[samples[5*(v+1)+u+1] for v in range(2) for u in range(3) if u!=side]
        if not all(178<=m<=199 and 16<=sd<=40 and 75<=sat<=100 and edge>=12
                   for m,sd,sat,_,edge in ice):
            continue
        if not all(f[2]<73 and f[0]<216 and f[4]<=16 for f in gaps):
            continue
        if any(f[4]>10 for i,f in enumerate(samples) if i//5 in (0,4) or i%5 in (0,4)):
            continue
        return (sx-64,y+h-129,129,129),cells


def tile_kind(f):
    if f is None:
        return '?'
    m,d,s,g,e=f
    if g>=32 and d>=32 and s>=105 and e>=16:
        return 'G'
    if g<=4:
        if 223<=m<=244 and 9<=d<=28 and s<=48 and 5<=e<=16:
            return 'W'
        if 178<=m<=206 and 14<=d<=28 and 74<=s<=105 and 7<=e<=19:
            return 'B'
        if m<218 and d<=11 and e<=5:
            return '.'
    return '?'


def grid_shape(grid,w,h):
    if len(grid)!=w*h or not (1<=w<=5 and 1<=h<=5):
        return None
    kinds=list(map(tile_kind,grid))
    colors=set(kinds)-{'G','.'}
    if '?' in kinds or len(colors)>1:
        return None
    cells=[(i%w,i//w) for i,k in enumerate(kinds) if k!='.']
    gems=[(i%w,i//w) for i,k in enumerate(kinds) if k=='G']
    if valid_shape(cells,w,h):
        return cells,gems


def gem_side_t(box,sx,ty,anchors,sample,audit):
    # 四个独立宝石反推格网；两个空角都必须实测为背景。
    x,y,w,h=box
    if not (len(anchors)==4 and 82<=w<=91 and 105<=h<=133 and abs(x+w/2-sx)<=9):return None
    left=round(min(ax for ax,ay in anchors))-21
    top=round(min(ay for ax,ay in anchors))-21
    if abs(left+43-x-w/2)>5 or abs(top+129-y-h)>6 or abs(top+64-ty)>24:return None
    cells=[]
    for ax,ay in anchors:
        u=round((ax-left-21)/43); v=round((ay-top-21)/43)
        if abs(ax-left-21-43*u)>5 or abs(ay-top-21-43*v)>5:return None
        cells.append((u,v))
    if not any(set(cells)=={(s,0),(s,1),(s,2),(1-s,1)} for s in (0,1)):return None
    cells.sort(key=lambda p:(p[1],p[0]))
    for d in (0,2):
        grid=[sample(left+21+43*u+d,top+21+43*v-d) for v in range(3) for u in range(2)]
        audit.append((box,anchors,d,grid))
        if grid_shape(grid,2,3)!=(cells,cells):return None
    return (left,top,86,129),cells,cells.copy()


def vertical_l_rect(box,sx,cy,anchor,u,v):
    # 完整蓝冰边缘可能超出固定槽框；只采用与短边宝石对齐的实测轮廓。
    x,y,w,h=box
    ax,ay=anchor
    if (83<=w<=90 and 124<=h<=133 and abs(x+w/2-sx)<=6 and abs(y+h/2-cy)<=5
            and abs(ax-x-(u+.5)*w/2)<=4 and abs(ay-y-(v+.5)*h/3)<=5):
        return box
    return (sx-43,cy-64,86,129)


def full_elbow_rect(sx,ty,local,anchors,jewels):
    # 完整大 L 以实测边界为准，避免固定槽心截去蓝冰侧边。
    if len(local)==1 and len(anchors)==len(jewels)>=2:
        x,y,w,h=local[0]
        if (126<=w<=133 and 126<=h<=133 and abs(x+w/2-sx)<=8 and abs(y+h/2-ty)<=7
                and all(sum(abs(ax-x-(u+.5)*w/3)<=5 and abs(ay-y-(v+.5)*h/3)<=5
                            for ax,ay in anchors)==1 for u,v in jewels)):
            return local[0]
    return (sx-64,ty-64,129,129)


def shifted_diagonal(box,sx,ty,anchor,sample,audit):
    x,y,w,h=box
    cx,cy=map(round,anchor)
    if not (81<=w<=91 and 81<=h<=91 and abs(cx-sx)<=9 and abs(cy-ty)<=24
            and 17<=abs(x+w/2-cx)<=26 and 17<=abs(y+h/2-cy)<=26):return None
    u=int(x+w/2>cx)*2; v=int(y+h/2>cy)*2
    cells=sorted([(u,v),(1,1),(2-u,2-v)],key=lambda p:p[1])
    rect=(cx-64,cy-64,129,129)
    probes=[[sample(cx+43*(i-1)+d,cy+43*(j-1)-d) for j in range(3) for i in range(3)] for d in (0,-2)]
    audit.append((rect,probes))
    for grid in probes:
        if grid_shape(grid,3,3)!=(cells,[(1,1)]):return None
        white=[f[0] for f in grid if tile_kind(f)=='W']
        if len(white)!=2 or abs(white[0]-white[1])>5:return None
    return rect,cells,[(1,1)]


def recover_grid(box,sx,ty,sample,audit,gem_anchor=None):
    # 轮廓可能基本完整但固定 5x5 采样与偶数列错位，不能只恢复残缺框。
    x,y,bw,bh=box
    # 白色斜三格缺一个端点时，残框是偏心的 2×2；按保留的边反推中心。
    dx=x+bw/2-sx
    hits={}
    if 81<=bw<=91 and 81<=bh<=91 and 17<=abs(dx)<=26:
        for top in (y,y+bh-129):
            if abs(top+64-ty)>24:continue
            end_x=0 if dx<0 else 2
            end_y=0 if top==y else 2
            diagonal=sorted([(end_x,end_y),(1,1),(2-end_x,2-end_y)],key=lambda p:p[1])
            rect=(sx-64,top,129,129)
            probes=[[sample(sx+43*(u-1)+d,top+21+43*v-d) for v in range(3) for u in range(3)] for d in (0,3)]
            audit.append((rect,probes))
            kinds={pt:'W' for pt in diagonal}
            jewels=[]
            if gem_anchor is not None:
                ax,ay=gem_anchor
                # 残框可能保留中央宝石与一端白冰。仍需两次采样确认另外八格。
                if abs(ax-sx)<=8 and abs(ay-(top+64))<=8:
                    jewels=[(1,1)]
                elif abs(ax-(sx+43*(end_x-1)))<=6 and abs(ay-(top+21+43*end_y))<=6:
                    jewels=[(end_x,end_y)]
                else:
                    continue
                kinds[jewels[0]]='G'
            if all(all(tile_kind(f)==kinds.get((i%3,i//3),'.') for i,f in enumerate(grid)) for grid in probes):
                hits[tuple(diagonal)]=(rect,diagonal,jewels)
        if len(hits)>1:raise ValueError('斜三格端点冲突')
        if hits:return next(iter(hits.values()))
    hits={}
    for w in range(1,6):
        left=sx-43*w//2
        if not (-5<=43*w-bw<=36 and min(abs(x-left),abs(x+bw-left-43*w))<=5):
            continue
        for h in range(1,6):
            if not -5<=43*h-bh<=36:
                continue
            for top in dict.fromkeys((ty-43*h//2,y,y+bh-43*h)):
                center=top+43*h//2
                if abs(center-ty)>19:
                    continue
                edge=min(abs(top-y),abs(top+43*h-y-bh))
                # 雪地可能让原框上下沿偏移，托盘中线反推的中心也必须允许采样。
                if edge>5 and abs(center-ty)>3:
                    continue
                rect=(left,top,43*w,43*h)
                probes=[]
                for shift in (0,3):
                    grid=[sample(left+21+43*u+shift,top+21+43*v-shift)
                          for v in range(h) for u in range(w)]
                    probes.append(grid)
                audit.append((rect,probes))
                shape=grid_shape(probes[0],w,h)
                if not shape or len(shape[0])<2 or shape!=grid_shape(probes[1],w,h):
                    continue
                # 外圈仍在槽位内的格心必须是背景，防止截短长条或漏掉侧翼。
                ring=[(left+21+43*u,top+21+43*v) for u in range(-1,w+1) for v in range(-1,h+1)
                      if u in (-1,w) or v in (-1,h)]
                ring=[(a,b) for a,b in ring if abs(a-sx)<=90 and abs(b-center)<=90]
                outer=[sample(a,b) for a,b in ring]
                # 双宝石横 L：上沿和宽度完整，底边可能被雪地吞掉。仅容忍
                # 对角外圈的低边缘背景，不跳过任何正邻格、宝石或实际冰纹。
                if ((w,h)==(3,2) and abs(bw-129)<=4 and 56<=bh<=79 and abs(top-y)<=3
                        and len(shape[1])==2 and any(set(shape[0])=={(0,0),(1,0),(2,0),(u,1)} for u in (0,2))
                        and all(sum(tile_kind(f)=='B' for f in g)==2 for g in probes)):
                    outer=[f for (a,b),f in zip(ring,outer) if not (abs(a-sx)>80 and abs(b-center)>60
                           and f and f[0]<218 and f[1]<=30 and f[3]<=4 and f[4]<=6)]
                # 完整白色六格：两次采样都要同色、无缺角，才容许外圈低边缘雪纹。
                solid=(w*h==6 and abs(bw-43*w)<=3 and abs(bh-43*h)<=3 and
                       abs(top-y)<=2 and abs(left-x)<=3 and
                       all(all(tile_kind(f)=='W' for f in g) and
                           max(f[0] for f in g)-min(f[0] for f in g)<=5 for g in probes))
                # 残缺白色侧 T 的上沿可能融入雪地。只信底边对齐、四格同纹且
                # 两处缺角均为背景的双采样；侧翼仍严格检查，防止截短真实五格。
                side_t=((w,h)==(2,3) and abs(bw-86)<=4 and 105<=bh<=124 and
                        top==y+bh-129 and not shape[1] and any(
                            set(shape[0])=={(u,0),(0,1),(1,1),(u,2)} for u in (0,1)) and
                        all(all(tile_kind(g[v*2+u])=='W' for u,v in shape[0]) and
                            max(g[v*2+u][0] for u,v in shape[0])-min(g[v*2+u][0] for u,v in shape[0])<=5
                            for g in probes))
                # 单宝石竖折形：两处对角缺口、中央宝石和三格白冰须双采样一致。
                zigzag=((w,h)==(2,3) and abs(bw-86)<=4 and 105<=bh<=124 and top==y+bh-129
                        and len(shape[1])==1 and shape[1][0][1]==1
                        and any(set(shape[0])=={(u,0),(0,1),(1,1),(1-u,2)} for u in (0,1))
                        and all(sum(tile_kind(f)=='W' for f in g)==3 and
                                max(f[0] for f in g if tile_kind(f)=='W')-
                                min(f[0] for f in g if tile_kind(f)=='W')<=5 for g in probes))
                # 白色斜三格上沿融雪：底边和双采样九格一致才容许外圈弱雪纹。
                white_diag=((w,h)==(3,3) and abs(bw-129)<=4 and 105<=bh<=124
                            and top==y+bh-129 and not shape[1]
                            and shape[0] in ([(2,0),(1,1),(0,2)],[(0,0),(1,1),(2,2)])
                            and all(sum(tile_kind(f)=='W' for f in g)==3 and
                                    max(f[0] for f in g if tile_kind(f)=='W')-
                                    min(f[0] for f in g if tile_kind(f)=='W')<=5 for g in probes))
                if white_diag:
                    audit.append(('diagonal_ring',list(zip(ring,outer))))
                if side_t or zigzag or white_diag:
                    outer=[f for (a,b),f in zip(ring,outer) if not (abs(b-center)>70 and f and
                           f[0]<=222 and f[1]<=18 and f[3]<=4 and f[4]<=5)]
                if any(tile_kind(f)!='.' and not (solid and f and f[0]<214 and f[1]<=18
                        and f[3]<=4 and f[4]<=6) for f in outer):
                    continue
                key=tuple(map(tuple,shape))
                score=(abs(center-ty),edge,abs(left+43*w//2-sx))
                if key not in hits or score<hits[key][0]:
                    hits[key]=(score,(rect,*shape))
    if len(hits)==1:
        return next(iter(hits.values()))[1]
    if hits:
        raise ValueError('通用格点存在多个冲突形状')


def snow_corner_elbow(grid,plain,gems):
    # 宝石可分布在大 L 任意实体格；只剔除九格纹理确认的孤立雪角。
    if len(grid)!=9 or (len(gems),len(plain)) not in ((2,4),(3,3)):return None
    for x in (0,2):
        for y in (0,2):
            tips={(x,2-y),(2-x,y)}
            middle={(x,y),(x,1),(1,y)}
            jewels=set(gems)
            if len(jewels)!=len(gems) or not jewels.issubset(tips|middle):continue
            ice=(tips|middle)-jewels
            if set(plain)!=ice|{(2-x,2-y)}:continue
            kinds=['G' if (u,v) in jewels else 'B' if (u,v) in ice else '.' for v in range(3) for u in range(3)]
            if list(map(tile_kind,grid))==kinds:
                return sorted(ice,key=lambda pt:(pt[1],pt[0]))
    return None


def white_gem_grid23(box,sx,ty,anchor,sample,audit,second=None):
    # 用本牌底边和水平中心定位，不随其他槽位的残框改变格心。
    x,y,w,h=box
    left=round(x+w/2)-43
    top=y+h-129
    anchors=[anchor] if second is None else sorted((anchor,second))
    min_height=105 if second is None else 92
    if not (82<=w<=90 and min_height<=h<=128 and abs(left+43-sx)<=10 and abs(top+64-ty)<=24):return None
    shape=None
    for d in (0,2):
        def probe(u,v):return sample(left+21+43*u+d,top+21+43*v-d)
        grid=[probe(u,v) for v in range(3) for u in range(2)]
        sides=[probe(u,v) for u in (-1,2) for v in range(3)]
        ends=[probe(u,v) for u in (0,1) for v in (-1,3)]
        audit.append((box,anchors,d,grid,sides,ends))
        hit=grid_shape(grid,2,3)
        if not hit or len(hit[1])!=len(anchors) or (shape and shape!=hit):return None
        # 按格心一一配对。同列宝石横坐标的亚像素抖动不能决定上下次序。
        if second is not None:
            rectangle=len(hit[0])==6 and hit[1]==[(0,1),(1,1)]
            elbow=any(set(hit[0])=={(side,0),(side,1),(side,2),(1-side,end)}
                      for side in (0,1) for end in (0,2))
            if not (rectangle or elbow):return None
        remaining=list(anchors)
        for u,v in hit[1]:
            matches=[p for p in remaining if abs(p[0]-left-21-43*u)<=5 and abs(p[1]-top-21-43*v)<=5]
            if len(matches)!=1:return None
            remaining.remove(matches[0])
        ice=[f[0] for f in grid if tile_kind(f)=='W']
        if len(ice)!=len(hit[0])-len(anchors) or not ice or max(ice)-min(ice)>5:return None
        if any(tile_kind(f)!='.' for f in sides):return None
        if not all(f and f[0]<=222 and f[1]<=18 and f[3]<=4 and f[4]<=5 for f in ends):return None
        shape=hit
    return ((left,top,86,129),*shape)


def white_gem_four(box,sx,ty,anchor,sample,audit):
    x,y,w,h=box
    ax,ay=map(round,anchor)
    top=y+h-172
    row=round((ay-top-21)/43)
    if not (39<=w<=49 and 140<=h<=170 and abs(top+86-ty)<=18 and
            abs(ax-sx)<=10 and abs(x+w/2-ax)<=4 and 0<=row<4 and abs(ay-top-21-43*row)<=5):
        return None
    # 底边确定行号，宝石确定横向中心。双采样核实四格和十个外围空位。
    for d in (0,2):
        col=[sample(ax+d,top+21+43*i-d) for i in range(4)]
        ring=[sample(ax+43*j+d,top+21+43*i-d) for j in (-1,1) for i in range(4)]
        ring.extend(sample(ax+d,top+21+43*i-d) for i in (-1,4))
        audit.append((box,anchor,row,d,col,ring))
        if any(tile_kind(f)!='.' for f in ring) or tile_kind(col[row])!='G':return None
        ice=[f for i,f in enumerate(col) if i!=row]
        if not all(f and 224<=f[0]<=245 and 6<=f[1]<=22 and f[2]<45 and f[3]<=4 and 3<=f[4]<=16 for f in ice):return None
        if max(f[0] for f in ice)-min(f[0] for f in ice)>6:return None
    return (ax-21,top,43,172),[(0,i) for i in range(4)],[(0,row)]


def blue_stem_t(box,sx,ty,anchor,sample,audit):
    # 横梁边缘融入背景时，用下方宝石定位；两端都要有独立蓝冰证据。
    bx,by,bw,bh=box
    x,y=map(round,anchor)
    if not (50<=bw<=90 and 55<=bh<=78 and abs(x-sx)<=10 and abs(y-21-ty)<=20
            and abs(by+bh-y-22)<=6 and abs(bx+bw/2-x)<=12):return None
    for d in (0,2):
        def at(u,v):return sample(x+43*u+d,y+43*v-d)
        grid=[at(u,v) for v in (-1,0) for u in (-1,0,1)]
        outer=[at(u,-2) for u in (-1,0,1)]+[at(u,-1) for u in (-2,2)]
        bottom=at(0,1)
        audit.append((box,anchor,d,grid,outer,bottom))
        if list(map(tile_kind,grid))!=['B','B','B','.','G','.']:return None
        if any(tile_kind(f)!='.' for f in outer):return None
        if tile_kind(bottom)!='.' and not (bottom and bottom[0]<170 and bottom[1]<=18 and bottom[3]<=4 and bottom[4]<=5):return None
    return (x-64,y-64,129,86),[(0,0),(1,0),(2,0),(1,1)],[(1,1)]


def blue_gem_column2(box,sx,ty,anchor,sample,audit):
    # 窄框竖双格：宝石可在上端或下端，另一格必须是蓝冰。
    x,y,w,h=box
    ax,ay=map(round,anchor)
    if not (39<=w<=49 and 54<=h<=76 and abs(ax-x-w/2)<=8 and abs(ax-sx)<=29):return None
    hits=[]
    for row in (0,1):
        top=ay-21-43*row
        edge=y if row==0 else y+h
        if abs(edge-(top if row==0 else top+86))>7 or abs(top+43-ty)>20:continue
        rect=(ax-21,top,43,86)
        cells=[(0,0),(0,1)]; jewels=[(0,row)]
        for d in (0,2):
            grid=[sample(ax+d,top+21+43*v-d) for v in range(2)]
            sides=[sample(ax+d+43*u,top+21+43*v-d) for u in (-1,1) for v in range(2)]
            ends=[sample(ax+d,top+21+43*v-d) for v in (-1,2)]
            audit.append((box,anchor,row,d,grid,sides,ends))
            if grid_shape(grid,1,2)!=(cells,jewels):break
            if any(tile_kind(f)!='.' for f in sides):break
            if not all(f and f[0]<=222 and f[1]<=18 and f[3]<=4 and f[4]<=5 for f in ends):break
        else:hits.append((rect,cells,jewels))
    return hits[0] if len(hits)==1 else None


def blue_corner_three(box,sx,ty,anchor,sample,audit):
    # 宽度完整、上沿截短；底角宝石及底边同时限定两行的位置。
    x,y,w,h=box
    ax,ay=map(round,anchor)
    u=int(ax>x+w/2)
    left,top=ax-21-43*u,ay-64
    if not (82<=w<=91 and 54<=h<=76 and abs(left+43-sx)<=10 and abs(top+43-ty)<=20
            and abs(left+43-x-w/2)<=4 and abs(top+86-y-h)<=4):return None
    cells=[(u,0),(0,1),(1,1)]
    for d in (0,2):
        grid=[sample(left+21+43*i+d,top+21+43*j-d) for j in range(2) for i in range(2)]
        audit.append((box,anchor,d,grid))
        if grid_shape(grid,2,2)!=(cells,[(u,1)]):return None
        ice=[f[0] for f in grid if tile_kind(f)=='B']
        if len(ice)!=2 or abs(ice[0]-ice[1])>6:return None
    return (left,top,86,86),cells,[(u,1)]


def blue_gem_pair(box,sx,ty,anchor,sample,audit):
    x,y,w,h=box
    ax,ay=map(round,anchor)
    if not (38<=w<=70 and 38<=h<=70 and 13<=abs(ax-sx)<=29 and
            abs(ax-x-w/2)<=14 and abs(ay-y-h/2)<=14):
        return None
    dx=43 if ax<sx else -43
    hits=[]
    for dy in (-43,43):
        if abs(ay+dy/2-ty)>25:continue
        pts=((ax,ay),(ax+dx,ay+dy),(ax,ay+dy),(ax+dx,ay))
        grids=[[sample(a+d,b-d) for a,b in pts] for d in (0,3)]
        audit.append((anchor,dx,dy,grids))
        kinds=[list(map(tile_kind,g)) for g in grids]
        matches=[k==['G','B','.','.'] for k in kinds]
        # 只允许宝石同排的空角出现弱雪斑；另一空角及两块实体必须双采样吻合。
        if all(k==['G','B','.','?'] for k in kinds):
            spot=[g[3] for g in grids]
            if (all(f and 170<=f[0]<=180 and 12<=f[1]<=18 and 55<=f[2]<=66
                    and f[3]==0 and 4<=f[4]<=6 for f in spot)
                    and abs(spot[0][0]-spot[1][0])<=3 and abs(spot[0][2]-spot[1][2])<=3):
                matches=[True,True]
        if any(matches) and not all(matches):return None
        if all(matches):
            u,v=int(dx<0),int(dy<0)
            hits.append(((ax-21-43*u,ay-21-43*v,86,86),[(v^u,0),(1-(v^u),1)],[(u,v)]))
    if len(hits)==1:return hits[0]


def missing_blue_column(sx,ty,local,anchors,sample,audit):
    if len(anchors)!=2:return None
    if local:
        if len(local)!=1:return None
        x,y,w,h=local[0]
        if not (x==0 and sx==121 and 140<=w<=150 and 210<=h<=240):return None
    (a,b),(c,d)=sorted(anchors,key=lambda p:p[1])
    if abs(a-c)>4 or abs((a+c)/2-sx)>7 or abs(d-b-43)>4:return None
    cx=round((a+c)/2);mid=round((b+d-43)/2)
    row=round((mid-ty)/43)+2
    if not 0<=row<=3:return None
    mid-=43*(row-2)
    if abs(mid-ty)>16:return None
    for delta in (0,-2):
        grid=[sample(cx+43*u+delta,mid+43*v-delta) for v in range(-2,3) for u in (-1,0,1)]
        audit.append((sx,mid,anchors,delta,grid))
        if any(tile_kind(f)!='.' for i,f in enumerate(grid) if i%3!=1):return None
        ice=[]
        for i,f in enumerate(grid[1::3]):
            if i in (row,row+1):
                if tile_kind(f)!='G':return None
            elif f and 193<=f[0]<=206 and 11<=f[1]<=22 and 70<=f[2]<=95 and f[3]<=4 and 6<=f[4]<=15:
                ice.append(f[0])
            else:return None
        if max(ice)-min(ice)>5:return None
    return (cx-21,mid-107,43,215),[(0,i) for i in range(5)],[(0,row),(0,row+1)]


def column5_rect(sx,ty,local,anchors):
    # 完整窄框与宝石中心相符时保留实测横边，避免把蓝冰底边切到框外。
    if len(local)==1 and anchors:
        x,y,w,h=local[0]
        center=x+w/2
        if (41<=w<=47 and 207<=h<=219 and abs(y+h/2-ty)<=3 and
                abs(center-sx)<=7 and all(abs(ax-center)<=4 for ax,ay in anchors)):
            return (x,ty-107,w,215)
    return (sx-21,ty-107,43,215)


def filter_tray_controls(boxes):
    anchors=[y+h/2 for x,y,w,h in boxes if 240<x+w/2<715 and 810<=y+h/2<=970]
    if not anchors:return boxes
    return [b for b in boxes if not (0<=b[0]<=3 and 945<=b[1]<=995 and
            100<=b[2]<=135 and 30<=b[3]<=90 and b[1]-max(anchors)>=70)]


def recognize(img,why=None,expected=None,vision=None):
    diagnostics={'size':img.shape[:2]}
    def reject(reason):
        trace('rejected',reason=reason,**diagnostics)
        if why is not None:
            why.append(reason)
        return None
    box = plan.find_board(img)
    diagnostics['box']=box
    if not box:
        return reject('未定位棋盘')
    x,y,w,h = box
    if abs(w/h-1) > .045 or y+h+.31*h > len(img):
        return reject(f'棋盘比例异常或托盘截断 {box}')
    # 统一到标定分辨率，裁掉两侧浏览器界面。棋盘检测框包含外沿。
    scale = 723/w
    # 保持原棋盘纵向尺度，向下多取样，不把长条压缩到旧的950像素画布。
    roi = img[y:y+round(h*1060/725), x:x+w]
    gray = cv2.cvtColor(cv2.resize(roi, (723,round(len(roi)*725/h))), cv2.COLOR_BGR2GRAY)
    # 彩色宝石遮挡格心；用饱和像素确认宝石，扩大采样至冰砖边缘。
    hsv=cv2.cvtColor(cv2.resize(roi,(723,len(gray))),cv2.COLOR_BGR2HSV)
    gem=(hsv[:,:,1]>135)&(hsv[:,:,2]>150)
    bd = plan.read_board(gray,(14,14,695,697))
    diagnostics['board']=bd
    centers = np.arange(8)*87+57
    for j in centers:
        for i in centers:
            m = gray[j-16:j+16,i-16:i+16].mean()
            if gem[j-16:j+16,i-16:i+16].mean()>.2 and gray[j-29:j+29,i-29:i+29].mean()>135:
                bd[j//87][i//87]=1
                continue
            if not (27 < m < 99 or 134 < m <= 255):
                return reject(f'格子亮度不明 r{j//87+1}c{i//87+1}={m:.0f}')
    if any(map(all,bd)) or any(map(all,zip(*bd))):
        return reject('满行或满列尚未消除')
    # 槽位中心ty，五格覆盖约747..962。避免把棋盘外沿和下方按钮算进来。
    def tray_scan(upper):
        found=plan.find_blocks(gray,(0,0,723,725),tray_offsets=(14,upper))
        # 扩扫时左下按钮会逐轮拉低托盘中心。只排除贴左边且远低于其他槽的短框。
        kept=filter_tray_controls(found)
        if trace_sink and kept!=found:
            diagnostics.setdefault('tray_controls',[]).append((upper,found,kept))
        return kept
    boxes=tray_scan(244)
    def tray_center(items):
        return round(float(np.median([by+bh/2 for _,by,_,bh in items]))) if items else 854
    ty = tray_center(boxes)
    # 微信窗口纵横比不同时，托盘相对棋盘的纵向位置会变化。按检测到的轮廓自适应托盘中心。
    for _ in range(3):
        if not boxes:
            break
        upper=max(244,ty-610)
        if upper<=244:
            break
        more=tray_scan(upper)
        if not more:
            break
        new=tray_center(more)
        boxes=more
        if abs(new-ty)<=1:
            ty=new
            break
        ty=new
    if trace_sink:
        diagnostics['raw_boxes']=list(boxes)
        diagnostics['gray']= [[round(float(gray[y-16:y+16,x-16:x+16].mean())) for x in centers] for y in centers]
    # 仅剩一张深蓝大 L 时，短轮廓自身的中点不可靠。用完整底边反推三行，
    # 必须独立命中五个蓝冰格和四个雪地空格，不根据预期手牌补格。
    if len(boxes)==1:
        bx,by,bw,bh=boxes[0]
        sx=min((121,362,603),key=lambda x:abs(x-bx-bw/2))
        cy=by+bh-65
        if (abs(bw-129)<=8 and 48<=bh<=116 and abs(bx+bw/2-sx)<=7
                and 820<=cy<=925 and cy+65<=len(gray)
                and gem[cy-65:cy+65,sx-65:sx+65].sum()<100):
            blue=set(); snow=set()
            for v in range(3):
                for u in range(3):
                    f=tile_features(gray,hsv,gem,sx+43*(u-1),cy+43*(v-1))
                    if f and 178<=f[0]<=195 and 14<=f[1]<=28 and 74<=f[2]<=100 and f[4]>=7:
                        blue.add((u,v))
                    elif f and f[0]<218 and f[1]<=11 and f[4]<=5:
                        snow.add((u,v))
            elbows=[{(side,v) for v in range(3)}|{(u,2) for u in range(3)} for side in (0,2)]
            if blue in elbows and len(snow)==4:
                rect=(sx-64,cy-64,129,129)
                probe=plan.read_block(gray,rect,ratio=.95,sd_min=6)
                if probe and set(probe['cells'])==blue:
                    diagnostics['blue_elbow']=(ty,cy,rect)
                    boxes=[rect]; ty=cy
    for idx,(bx,by,bw,bh) in enumerate(boxes):
        if not (33<=bw<=53 and bh>=180 and abs(by+bh/2-ty)<=15):
            continue
        rect=(round(bx+bw/2-21.5),ty-107,43,215)
        probe=plan.read_block(gray,rect,ratio=.95,sd_min=3.7)
        if probe and probe['n']==5:
            means=[row[0] for row in probe['means']]
            texture=[row[0] for row in probe['sds']]
            if min(means)>170 and max(means)-min(means)<8 and max(texture)-min(texture)<5:
                boxes[idx]=rect
    # 宝石不是白色：先按宝石中心和整格纹理复核，避免白块候选裁掉两翼。
    anchored_cards={}
    recovered={};slot_anchors={}
    gem_regions={}
    for sx in (121,362,603):
        _,_,stats,centroids=cv2.connectedComponentsWithStats(gem[ty-108:ty+109,sx-111:sx+111].astype(np.uint8))
        gem_regions[sx]=int(max(stats[1:,4],default=0))
        anchors=[(cx+sx-111,cy+(ty-108)) for (_,_,ww,hh,area),(cx,cy) in zip(stats[1:],centroids[1:])
                 if area>=100 and 12<=ww<=36 and 12<=hh<=36]
        slot_anchors[sx]=anchors
        # 单张偏心残框会带偏托盘扫描范围。直接验证两个可能端点，
        # 不依赖整槽连通域数量；仍要求两次九宫格采样都吻合。
        if len(boxes)==1:
            lx,ly,lw,lh=boxes[0]
            delta=lx+lw/2-sx
            if 81<=lw<=91 and 81<=lh<=91 and 17<=abs(delta)<=26:
                ex=sx+(43 if delta>0 else -43)
                ends=[(ex,ey) for ey in (ly+21,ly+lh-22)
                      if all(tile_kind(tile_features(gray,hsv,gem,ex+d,ey-d))=='G' for d in (0,3))]
                diagnostics['diagonal_probe']=(ty,anchors,ends)
                if len(ends)==1:
                    anchors=ends
        if not anchors:
            continue
        # 只剩一张牌时，雪地吞掉白冰上沿会带偏 ty。以中间宝石独立校准竖三格。
        local=[b for b in boxes if abs(b[0]+b[2]/2-sx)<111]
        # 上沿可能缺失。底边只用于分配行号，再用所有宝石独立反推中心。
        # 三颗宝石围绕底角时，残框可能把上端蓝冰整格裁掉。按底边复核完整九格。
        if len(local)==1 and len(anchors)==3 and 125<=local[0][2]<=134 and 85<=local[0][3]<=113:
            lx,ly,lw,lh=local[0]
            cx,cy=round(lx+lw/2),ly+lh-64
            for side in (0,2):
                jewels=[(side,1),(side,2),(1,2)]
                if abs(cx-sx)>10 or abs(cy-ty)>19 or not all(
                        sum(abs(ax-cx-43*(u-1))<=6 and abs(ay-cy-43*(v-1))<=6 for ax,ay in anchors)==1
                        for u,v in jewels):continue
                ice=[(side,0),(2-side,2)]
                grids=[[tile_features(gray,hsv,gem,cx+43*(u-1)+d,cy+43*(v-1)-d)
                        for v in range(3) for u in range(3)] for d in (0,2)]
                diagnostics.setdefault('clipped_blue_elbow',[]).append((local[0],grids))
                if all(snow_corner_elbow(g,ice+[(2-side,0)],jewels)==ice for g in grids):
                    rect=(lx,cy-65,lw,129)
                    anchored_cards[sx]=(rect,ice+jewels,jewels)
                    boxes[boxes.index(local[0])]=rect
                    if len(boxes)==1:ty=cy
                    break
            if sx in anchored_cards:continue
        if len(local)==1 and len(anchors)==4:
            full=gem_side_t(local[0],sx,ty,anchors,lambda a,b:tile_features(gray,hsv,gem,a,b),
                            diagnostics.setdefault('gem_side_t',[]))
            if full:
                anchored_cards[sx]=full
                boxes[boxes.index(local[0])]=full[0]
                if len(boxes)==1:ty=full[0][1]+64
                continue
        if len(local)==1 and len(anchors)==2 and 82<=local[0][2]<=90 and 92<=local[0][3]<=128:
            full=white_gem_grid23(local[0],sx,ty,anchors[0],lambda a,b:tile_features(gray,hsv,gem,a,b),
                                  diagnostics.setdefault('double_gem_grid23',[]),anchors[1])
            if full:
                anchored_cards[sx]=full
                boxes[boxes.index(local[0])]=full[0]
                if len(boxes)==1:ty=full[0][1]+64
                continue
        if len(local)==1 and 2<=len(anchors)<=3:
            lx,ly,lw,lh=local[0]
            base=ly+lh-108
            ys=sorted(ay for ax,ay in anchors)
            gem_rows=[round((ay-base)/43)+2 for ay in ys]
            mids=[ay-43*(v-2) for ay,v in zip(ys,gem_rows)]
            mid=round(float(np.median(mids)))
            if (36<=lw<=53 and 125<=lh<=225 and abs(lx+lw/2-sx)<=6 and
                    all(abs(ax-sx)<=6 for ax,ay in anchors) and max(mids)-min(mids)<=5 and
                    all(abs(c-base)<=7 for c in mids) and abs(mid-ty)<=45 and 810<=mid<=915):
                for sample_y in dict.fromkeys((mid,ty)):
                    if abs(sample_y-mid)>11:
                        continue
                    grid=[tile_features(gray,hsv,gem,sx+dx,sample_y+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
                    valid=white_column5(grid,gem_rows)
                    diagnostics.setdefault('white_column5',[]).append((sx,ty,mid,sample_y,valid,gem_rows,grid))
                    if valid:
                        rect=(sx-21,mid-107,43,215)
                        anchored_cards[sx]=(rect,[(0,v) for v in range(5)],[(0,v) for v in gem_rows])
                        boxes[boxes.index(local[0])]=rect
                        if len(boxes)==1:
                            ty=mid
                        break
                if sx in anchored_cards:
                    continue
        # 偏心双格可能是斜三格残框。必须同时匹配端点宝石和两组九格采样。
        if len(local)==len(anchors)==1:
            lx,ly,lw,lh=local[0]
            if 81<=lw<=91 and 81<=lh<=91 and 8<=abs(lx+lw/2-sx)<=35:
                audit=diagnostics.setdefault('grid_probes',{}).setdefault(sx,[])
                try:
                    probe=lambda a,b:tile_features(gray,hsv,gem,a,b)
                    tip=recovery.white_tip(local[0],sx,ty,anchors[0],probe,tile_kind,audit,
                        getattr(vision,'recovery',None),getattr(vision,'key',None))
                    if tip:
                        hit=tip[:3];recovered[sx]=tip[3]
                        diagnostics.setdefault('adaptive',{})[sx]=(local[0],tip[0],tip[3])
                    else:
                        hit=shifted_diagonal(local[0],sx,ty,anchors[0],probe,audit)
                    if not hit and 17<=abs(lx+lw/2-sx)<=26:
                        hit=recover_grid(local[0],sx,ty,probe,audit,anchors[0])
                except ValueError as exc:
                    return reject(f'{exc}，槽位 {sx}')
                if hit and hit[2]:
                    diagnostics.setdefault('grid_recovered',{})[sx]=(local[0],*hit)
                    anchored_cards[sx]=hit
                    boxes[boxes.index(local[0])]=hit[0]
                    if len(boxes)==1:
                        ty=hit[0][1]+64
                    continue
        # 雪地可能吞掉斜双格的白冰端。按宝石反推中心，不依赖偏移的托盘高度。
        if len(anchors)==1 and len(local)==1:
            ax,ay=map(round,anchors[0]); bx,by,bw,bh=local[0]
            # 压缩截图可能仅保留斜三格端点。宝石距槽中心一整格，区别于斜双格。
            if (38<=bw<=49 and 38<=bh<=49 and 37<=abs(ax-sx)<=50 and
                    abs(bx+bw/2-ax)<=4 and abs(by+bh/2-ay)<=4):
                u=2 if ax>sx else 0
                for v in (0,2):
                    cx=ax-43*(u-1);cy=ay-43*(v-1)
                    if abs(cy-ty)>26:continue
                    cells=sorted([(u,v),(1,1),(2-u,2-v)],key=lambda pt:pt[1])
                    probes=[[tile_features(gray,hsv,gem,cx+43*(i-1)+d,cy+43*(j-1)-d)
                             for j in range(3) for i in range(3)] for d in (0,2)]
                    diagnostics.setdefault('single_end_grid',[]).append((sx,cx,cy,probes))
                    if all(grid_shape(g,3,3)==(cells,[(u,v)]) and sum(tile_kind(f)=='W' for f in g)==2 for g in probes):
                        rect=(cx-64,cy-64,129,129)
                        anchored_cards[sx]=(rect,cells,[(u,v)])
                        boxes[boxes.index(local[0])]=rect
                        ty=tray_center(boxes)
                        break
                if sx in anchored_cards:continue
            if 82<=bw<=90 and 105<=bh<=128:
                grid23=white_gem_grid23(local[0],sx,ty,anchors[0],lambda a,b:tile_features(gray,hsv,gem,a,b),
                                         diagnostics.setdefault('white_gem_grid23',[]))
                if grid23:
                    anchored_cards[sx]=grid23
                    boxes[boxes.index(local[0])]=grid23[0]
                    if len(boxes)==1:ty=grid23[0][1]+64
                    continue
            if len(boxes)==1 and 140<=bh<=170:
                four=white_gem_four(local[0],sx,ty,anchors[0],lambda a,b:tile_features(gray,hsv,gem,a,b),
                                    diagnostics.setdefault('white_gem_four',[]))
                if four:
                    anchored_cards[sx]=four
                    boxes[0]=four[0]
                    ty=four[0][1]+86
                    continue
            probe=lambda a,b:tile_features(gray,hsv,gem,a,b)
            pair=blue_stem_t(local[0],sx,ty,anchors[0],probe,diagnostics.setdefault('blue_stem_t',[]))
            if not pair:
                pair=blue_gem_column2(local[0],sx,ty,anchors[0],probe,diagnostics.setdefault('blue_column2_probes',[]))
            if not pair:
                pair=blue_corner_three(local[0],sx,ty,anchors[0],probe,diagnostics.setdefault('blue_corner_probes',[]))
            if not pair:
                pair=blue_gem_pair(local[0],sx,ty,anchors[0],probe,diagnostics.setdefault('blue_pair_probes',[]))
            if pair:
                anchored_cards[sx]=pair
                boxes[boxes.index(local[0])]=pair[0]
                if len(boxes)==1:ty=pair[0][1]+43
                continue
            if (36<=bw<=54 and 36<=bh<=54 and 16<=abs(ax-sx)<=27
                    and abs(bx+bw/2-ax)<=5 and abs(by+bh/2-ay)<=5
                    and gem[ay-11:ay+11,ax-11:ax+11].mean()>.35):
                dx=43 if ax<sx else -43
                hits=[]
                for dy in (-43,43):
                    if abs(ay+dy/2-ty)>25:
                        continue
                    ice=tile_features(gray,hsv,gem,ax+dx,ay+dy)
                    blanks=[tile_features(gray,hsv,gem,a,b0) for a,b0 in ((ax,ay+dy),(ax+dx,ay))]
                    if (ice and 224<=ice[0]<=245 and 6<=ice[1]<=20 and ice[2]<45 and ice[3]<4
                            and all(f and f[0]<218 and f[1]<=10 and f[3]<4 for f in blanks)):
                        hits.append(dy)
                if len(hits)!=1:
                    return reject(f'偏心宝石未确认对角白冰，槽位 {sx}')
                dy=hits[0]; u,v=int(dx<0),int(dy<0)
                rect=(ax-21-43*u,ay-21-43*v,86,86)
                anchored_cards[sx]=(rect,[(u,v),(1-u,1-v)],[(u,v)])
                boxes[boxes.index(local[0])]=rect
                diagnostics.setdefault('diagonal_white',[]).append((sx,ax,ay,dx,dy))
                continue
        # 两端宝石相距两格时，用中点复核白冰，避免轮廓偏移导致中间断开。
        if len(anchors)==2 and len(local)==1:
            (x1,y1),(x2,y2)=sorted(anchors,key=lambda pt:pt[1])
            ax,ay=round((x1+x2)/2),round((y1+y2)/2)
            bx,by,bw,bh=local[0]
            if (abs(x1-x2)<=5 and abs(y2-y1-86)<=6 and abs(ax-sx)<=5 and abs(ay-ty)<=12
                    and abs(bx+bw/2-ax)<=6 and abs(by+bh/2-ay)<=10 and 33<=bw<=54 and 117<=bh<=141):
                mid=np.s_[ay-11:ay+11,ax-11:ax+11]
                tile=gray[mid]
                if (224<tile.mean()<245 and 3<tile.std()<10 and hsv[mid][:,:,1].mean()<45
                        and gem[mid].mean()<.04 and all(gem[cy-11:cy+11,ax-11:ax+11].mean()>.35
                        for cy in (ay-43,ay+43))):
                    rect=(ax-21,ay-64,43,129)
                    anchored_cards[sx]=(rect,[(0,0),(0,1),(0,2)],[(0,0),(0,2)])
                    boxes[boxes.index(local[0])]=rect
                    diagnostics.setdefault('vertical3_pair',[]).append((sx,ty,ax,ay))
                    continue
        if len(anchors)==1 and len(local)==1:
            ax,ay=map(round,anchors[0])
            bx,by,bw,bh=local[0]
            if (abs(ax-sx)<=5 and abs(ay-ty)<=16 and abs(bx+bw/2-ax)<=6
                    and 33<=bw<=54 and 109<=bh<=141 and abs(by+bh/2-ay)<=16
                    and gem[ay-11:ay+11,ax-11:ax+11].mean()>.35):
                def white_ice(cx,cy):
                    region=np.s_[cy-11:cy+11,cx-11:cx+11]
                    tile=gray[region]
                    return (tile.shape==(22,22) and 224<tile.mean()<245 and 3<tile.std()<10
                            and hsv[region][:,:,1].mean()<45 and gem[region].mean()<.04)
                ends=[gray[cy-11:cy+11,ax-11:ax+11] for cy in (ay-43,ay+43)]
                if (all(white_ice(ax,ay+j) for j in (-43,43))
                        and not any(white_ice(ax,ay+j) for j in (-86,86))
                        and not any(white_ice(ax+i,ay+j) for i in (-43,43) for j in (-43,0,43))
                        and cv2.matchTemplate(ends[0],ends[1],cv2.TM_CCOEFF_NORMED)[0,0]>.55):
                    rect=(ax-21,ay-64,43,129)
                    anchored_cards[sx]=(rect,[(0,0),(0,1),(0,2)],[(0,1)])
                    boxes[boxes.index(local[0])]=rect
                    diagnostics.setdefault('vertical3',[]).append((sx,ty,ax,ay))
                    continue
        # 竖向四格 L 的短边宝石可定位两列三行；必须同时确认另一列和两个空位。
        if len(local)==1 and len(anchors)==1:
            lx,ly,lw,lh=local[0]
            ax,ay=anchors[0]
            u=int(ax>sx); v=2 if ay>ty else 0
            cy=round(ay+(1-v)*43)
            if (abs(lx+lw/2-sx)<=6 and abs(lw-86)<=7 and 96<=lh<=134
                    and abs(ax-(sx-21+43*u))<=5 and abs(cy-ty)<=15
                    and abs((ly+lh if v else ly)-(cy+65 if v else cy-64))<=7):
                grid={(i,j):tile_features(gray,hsv,gem,sx-21+43*i,cy+43*(j-1))
                      for j in range(3) for i in range(2)}
                diagnostics.setdefault('vertical_L_grid',[]).append((sx,cy,u,v,list(grid.values())))
                if all(grid.values()):
                    bar=[grid[1-u,j] for j in range(3)]
                    empty=[grid[u,j] for j in range(3) if j!=v]
                    if (grid[u,v][3]>=18 and all(178<=m<=201 and 13<=sd<=40 and 70<=sat<=104
                            and pct<=4 and edge>=8 for m,sd,sat,pct,edge in bar)
                            and max(f[0] for f in bar)-min(f[0] for f in bar)<=9
                            and all(f[0]<216 and f[1]<=12 and f[3]<=4 and f[4]<=6 for f in empty)):
                        rect=vertical_l_rect(local[0],sx,cy,anchors[0],u,v)
                        diagnostics.setdefault('vertical_L_edges',[]).append((sx,local[0],anchors[0],rect))
                        cells=[pos for pos in grid if pos[0]!=u or pos[1]==v]
                        anchored_cards[sx]=(rect,cells,[(u,v)])
                        boxes[boxes.index(local[0])]=rect
                        continue
        # 2x2 浅蓝冰：雪花会抬高格心标准差，独立复核冰砖底边及背景中位数。
        if any(abs(bx+bw/2-sx)<=7 and abs(by+bh/2-ty)<=7 and
               abs(bw-86)<=10 and abs(bh-86)<=10 for bx,by,bw,bh in boxes):
            cells=[]; jewels=[]; blank=[]
            for v,cy in enumerate((ty-21,ty+22)):
                for u,cx in enumerate((sx-21,sx+22)):
                    region=np.s_[cy-11:cy+11,cx-11:cx+11]
                    edge=gem[cy+12:cy+20,cx-15:cx+15].mean()
                    med=np.median(gray[region]); sat=hsv[region][:,:,1].mean()
                    if edge>.32 and gem[region].mean()>.18 and any(
                            abs(ax-cx)<=6 and abs(ay-cy)<=6 for ax,ay in anchors):
                        jewels.append((u,v)); cells.append((u,v))
                    elif edge>.32 and 191<med<210 and 68<sat<100:
                        cells.append((u,v))
                    elif edge<.08 and gem[region].mean()<.04 and med<190 and sat<74:
                        blank.append((u,v))
            if len(cells)==3 and len(blank)==1 and len(jewels)==len(anchors):
                rect=(sx-43,ty-43,86,86)
                anchored_cards[sx]=(rect,cells,jewels)
                boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                continue
            # 斜双格（1颗宝石 + 1块对角线冰块）：空槽虚影比真实冰块暗且
            # 没有高饱和底边。只有另外两角独立判空，才确认是两格而非小L。
            if (len(cells)==2 and len(blank)==2 and len(jewels)==len(anchors)==1 and
                    cells[0][0]+cells[1][0]==1 and cells[0][1]+cells[1][1]==1):
                rect=(sx-43,ty-43,86,86)
                anchored_cards[sx]=(rect,cells,jewels)
                boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                diagnostics.setdefault('diagonal_light',[]).append((sx,ty,cells,jewels))
                continue
        # 超宽轮廓中的浅蓝竖五连：高饱和底边可侵入格心，另用宝石连通域交叉确认。
        if len(local)==1 and len(anchors)>=2:
            lx,ly,lw,lh=local[0]
            if 203<=lh<=228 and lw>55 and lx<=sx-16 and lx+lw>=sx+16 and abs(ly+lh/2-ty)<=8:
                grid=[tile_features(gray,hsv,gem,sx+dx,ty+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
                jewels=blue_column5(grid)
                diagnostics.setdefault('blue_column5',[]).append((sx,ty,anchors,jewels))
                if jewels and len(anchors)==len(jewels) and all(
                        any(abs(ax-sx)<=7 and abs(ay-(ty+43*(v-2)))<=8 for ax,ay in anchors)
                        for _,v in jewels):
                    rect=(sx-21,ty-107,43,215)
                    anchored_cards[sx]=(rect,[(0,v) for v in range(5)],jewels)
                    boxes[boxes.index(local[0])]=rect
                    continue
        if len(anchors)==2 and (not local or local[0][0]==0):
            recovered=missing_blue_column(sx,ty,local,anchors,lambda a,b:tile_features(gray,hsv,gem,a,b),
                                          diagnostics.setdefault('missing_blue_column',[]))
            if recovered:
                anchored_cards[sx]=recovered
                boxes=[b for b in boxes if b not in local]+[recovered[0]]
                continue
        # 竖五连末端可能与托盘按钮粘连。先验证五个格心和两侧，再替换轮廓。
        if len(gray)>=ty+108 and all(abs(ax-sx)<=7 for ax,ay in anchors):
            jewels=[]; valid=True
            for v,cy in enumerate(range(ty-86,ty+87,43)):
                region=np.s_[cy-11:cy+11,sx-11:sx+11]
                patch=gray[region]
                if (any(abs(ay-cy)<=7 for ax,ay in anchors) and
                        gem[region].mean()>.18 and patch.std()>12):
                    jewels.append((0,v))
                else:
                    sat=hsv[region][:,:,1].mean()
                    white=224<patch.mean()<245 and 3.5<patch.std()<9 and sat<40
                    # 蓝冰普通格有高饱和底边，但格心不是宝石。不能只接受白冰。
                    blue=(194<patch.mean()<206 and 5.5<patch.std()<10 and 70<sat<95
                          and gem[cy+12:cy+20,sx-15:sx+15].mean()>.3)
                    # 深蓝冰的底边没有浅蓝冰的高饱和带，改用格心纹理与饱和度。
                    dark=(179<patch.mean()<194 and 8<patch.std()<14 and 74<sat<100)
                    if not (white or blue or dark) or gem[region].mean()>=.05:
                        valid=False
                for cx in (sx-43,sx+43):
                    side=gray[cy-11:cy+11,cx-11:cx+11]
                    if side.mean()>220 or side.std()>6:
                        valid=False
            if valid and len(jewels)==len(anchors):
                rect=column5_rect(sx,ty,local,anchors)
                diagnostics.setdefault('column5_edges',[]).append((sx,local,anchors,rect))
                anchored_cards[sx]=(rect,[(0,v) for v in range(5)],jewels)
                boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                continue
        # 残缺白色大 L：以宝石连通域核对格心，按宝石位置校正纵向偏移。
        if len(local)==1 and 1<=len(anchors)<=3:
            lx,ly,lw,lh=local[0]
            wide=abs(lx+lw/2-sx)<=7 and abs(lw-129)<=7
            # 白冰与雪地粘连时，右侧白格可能没有轮廓，框中心随之左偏。
            # 只在框仍覆盖本槽位且 5x5 逐格复核通过时接受，不按宽度猜形状。
            clipped=(80<=lw<=118 and sx-68<=lx<=sx+10 and sx-10<=lx+lw<=sx+68
                     and ly<=ty-10 and ly+lh>=ty+20)
            short_elbow=wide and len(anchors)==2 and 90<=lh<96 and abs(ly+lh-ty-64)<=14
            if short_elbow or ((wide or clipped) and 96<=lh<=135):
                jewels=[]; centers=[]
                for ax,ay in anchors:
                    u=round((ax-sx)/43)+1; v=round((ay-ty)/43)+1
                    if not (0<=u<=2 and 0<=v<=2 and abs(ax-sx-43*(u-1))<=7):
                        break
                    jewels.append((u,v)); centers.append(ay-43*(v-1))
                if (len(centers)==len(anchors) and len(set(jewels))==len(anchors)
                        and max(centers)-min(centers)<=6):
                    mid=round(float(np.median(centers)))
                    if abs(mid-ty)<=14:
                        sample_y=mid if short_elbow else ty
                        grid=[tile_features(gray,hsv,gem,sx+dx,sample_y+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
                        cells=white_elbow(grid,jewels)
                        if short_elbow and (any(v!=2 for u,v in jewels) or abs(ly+lh-mid-64)>5):cells=None
                        diagnostics.setdefault('white_gem_grid',[]).append((sx,ty,mid,jewels,cells))
                        if cells:
                            rect=(sx-64,mid-64,129,129)
                            anchored_cards[sx]=(rect,cells,jewels)
                            boxes[boxes.index(local[0])]=rect
                            if len(boxes)==1:
                                ty=mid
                            continue
        # 3x3 宝石牌：按固定槽位复核九格。浅蓝冰比同亮度雪地饱和，
        # 白冰可能没有轮廓。只接受完整大 L 或三连对角线，不任意删格。
        cells=[]; jewels=[]; unsure=False
        for v in range(3):
            for u in range(3):
                cx=sx+43*(u-1); cy=ty+43*(v-1)
                region=np.s_[cy-11:cy+11,cx-11:cx+11]
                patch=gray[region]; mean=patch.mean(); sd=patch.std()
                sat=hsv[region][:,:,1].mean()
                if (any(abs(ax-cx)<=7 and abs(ay-cy)<=7 for ax,ay in anchors)
                        and gem[region].mean()>.18 and sd>12):
                    jewels.append((u,v))
                elif not (224<mean<245 and 3.5<sd<9 and sat<40 or
                          191<mean<209 and 5<sd<13 and sat>69 or
                          179<mean<194 and 8<sd<14 and 74<sat<100):
                    if sd>6 or mean>220 or gem[region].mean()>.1:
                        unsure=True
                    continue
                cells.append((u,v))
        forms=[{(i,i) for i in range(3)},{(i,2-i) for i in range(3)}]
        forms.extend({(x,i) for i in range(3)}|{(i,y) for i in range(3)}
                     for x in (0,2) for y in (0,2))
        if not unsure and len(jewels)==len(anchors) and set(cells) in forms:
            rect=full_elbow_rect(sx,ty,local,anchors,jewels) if len(cells)==5 else (sx-64,ty-64,129,129)
            anchored_cards[sx]=(rect,cells,jewels)
            boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
            continue
        # 缩放或压缩后蓝色折形下沿可能只剩半格。只在一条横边和中央宝石
        # 对齐时重建两行，六个格心均须有证据，不用断点预期替代识别。
        if len(anchors)==1 and len(local)==1:
            ax,ay=map(round,anchors[0]); bx,by,bw,bh=local[0]
            if (abs(ax-sx)<=5 and abs(bx+bw/2-ax)<=6 and abs(bw-129)<=8 and 56<=bh<=79
                    and gem[ay-11:ay+11,ax-11:ax+11].mean()>.35):
                hits=[]
                for row in (0,1):
                    top=ay-21-43*row
                    if abs((by if row==0 else by+bh)-(top+86*row))>6 or abs(top+43-ty)>20:
                        continue
                    cells=[]; empty=[]
                    for v in range(2):
                        for u in range(3):
                            if (u,v)==(1,row):
                                cells.append((u,v)); continue
                            f=tile_features(gray,hsv,gem,ax+43*(u-1),ay+43*(v-row))
                            if not f or f[3]>=5:
                                continue
                            if 179<=f[0]<=194 and 15<=f[1]<=28 and 74<=f[2]<=100:
                                cells.append((u,v))
                            elif f[0]<220 and f[1]<=10:
                                empty.append((u,v))
                    if set(empty) in ({(0,0),(2,1)},{(2,0),(0,1)}) and len(cells)==4:
                        hits.append(((ax-64,top,129,86),cells,[(1,row)]))
                if len(hits)==1:
                    anchored_cards[sx]=hits[0]
                    boxes[boxes.index(local[0])]=hits[0][0]
                    diagnostics.setdefault('blue_z',[]).append((sx,ax,ay,local[0]))
                    continue
        for cols,rows in ((3,2),(2,3)):
            mid=ty
            if rows==3 and len(local)==1 and 2<=len(anchors)<=3:
                lx,ly,lw,lh=local[0]
                # 上沿缺失会抬高轮廓中心的 y 值；用底边确定行号，再用宝石校准。
                base=ly+lh-65
                offsets=[round((ay-base)/43) for ax,ay in anchors]
                mids=[ay-43*k for (_,ay),k in zip(anchors,offsets)]
                if (abs(lw-86)<=7 and 96<=lh<=135 and abs(lx+lw/2-sx)<=6 and
                        all(abs(abs(ax-sx)-21.5)<=6 for ax,ay in anchors) and
                        all(abs(k)<=1 for k in offsets) and max(mids)-min(mids)<=5 and
                        all(abs(y0-base)<=7 and abs(y0-ty)<=22 for y0 in mids)):
                    mid=round(float(np.median(mids)))
                    grid=[tile_features(gray,hsv,gem,sx+dx,mid+dy) for dy in (-43,0,43) for dx in (-21,22)]
                    diagnostics.setdefault('vertical_grid',[]).append((sx,ty,mid,anchors,grid))
                    jewels=sorted([(int(ax>sx),k+1) for (ax,_),k in zip(anchors,offsets)],key=lambda t:(t[1],t[0]))
                    if white_rectangle6(grid,jewels):
                        rect=(sx-43,mid-64,86,129)
                        cells=[(u,v) for v in range(3) for u in range(2)]
                        anchored_cards[sx]=(rect,cells,jewels)
                        boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                        diagnostics.setdefault('white_rectangle6',[]).append((sx,mid,jewels))
                        break
                    cells=blue_side_T(grid,jewels)
                    if cells:
                        rect=(sx-43,mid-64,86,129)
                        anchored_cards[sx]=(rect,cells,jewels)
                        boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                        diagnostics.setdefault('blue_side_T',[]).append((sx,mid,cells,jewels))
                        break
            rect=(round(sx-21.5*cols),round(mid-21.5*rows),43*cols,43*rows)
            cells=[]; jewels=[]; valid=True
            for v in range(-1,rows+1):
                for u in range(-1,cols+1):
                    cx=rect[0]+43*u+22; cy=rect[1]+43*v+22
                    patch=gray[cy-11:cy+11,cx-11:cx+11]
                    white=224<patch.mean()<245 and 3.5<patch.std()<9
                    if not (0<=u<cols and 0<=v<rows):
                        if white:
                            valid=False
                        continue
                    if (any(abs(ax-cx)<=7 and abs(ay-cy)<=7 for ax,ay in anchors)
                            and gem[cy-11:cy+11,cx-11:cx+11].mean()>.18 and patch.std()>12):
                        jewels.append((u,v))
                    elif not white:
                        if patch.std()>4.6 or patch.mean()>220:
                            valid=False
                        continue
                    cells.append((u,v))
            if (valid and len(jewels)==len(anchors) and len(cells)==4 and
                    len({u for u,v in cells})==cols and len({v for u,v in cells})==rows):
                anchored_cards[sx]=(rect,cells,jewels)
                boxes=[b for b in boxes if abs(b[0]+b[2]/2-sx)>111]+[rect]
                break
    # 单张斜三格：用原始槽位采样确认形状，再以仍完整的上下边定位。
    if len(boxes)==1:
        lx,ly,lw,lh=boxes[0]
        sx=min((121,362,603),key=lambda x:abs(x-lx-lw/2))
        if (sx not in anchored_cards and gem_regions[sx]<100 and 96<=lw<=133 and 96<=lh<=133
                and abs(lx+lw/2-sx)<=18 and min(abs(lx-sx+64),abs(lx+lw-sx-65))<=6):
            grid=[tile_features(gray,hsv,gem,sx+dx,ty+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
            cells=blue_diagonal3(grid)
            if cells:
                # 被裁掉的角与另一端完整的角在同一对角线上。
                left_missing=abs(lx-sx+64)>6
                top_missing=left_missing==(cells[0][0]==0)
                mid=(ly+lh-65 if top_missing else ly+64) if lw<122 else ty
                if abs(mid-ty)<=17:
                    rect=(sx-64,mid-64,129,129)
                    diagnostics['blue_diagonal3']=(boxes[0],ty,mid,cells,grid)
                    anchored_cards[sx]=(rect,cells,[])
                    boxes=[rect]; ty=mid
    # 每个槽位独立复核白冰长条。上端残缺时用底边定位，不依赖剩余牌数。
    column_centers=[]
    for idx,(lx,ly,lw,lh) in enumerate(boxes):
        sx=min((121,362,603),key=lambda x:abs(x-lx-lw/2))
        narrow=35<=lw<=53 and 110<=lh<185 and abs(lx+lw/2-sx)<=6
        if (sx not in anchored_cards and (narrow or 185<=lh<=246) and lx<=sx-16 and lx+lw>=sx+16 and
                min(abs(lx-sx+21),abs(lx+lw-sx-22))<=7 and gem_regions[sx]<100):
            hits=[]
            base=ly+lh-108 if narrow else ty
            for mid in range(base-24,base+25,2):
                if abs(mid-ty)>60 or not 810<=mid<=920:
                    continue
                if mid<108 or mid+108>len(gray):
                    continue
                col=[tile_features(gray,hsv,gem,sx,mid+43*i) for i in range(-2,3)]
                if not all(222<=m<=245 and 6<=sd<=32 and sat<45 and pct<=4 and 3<=edge<=16
                           for m,sd,sat,pct,edge in col):
                    continue
                if max(f[0] for f in col)-min(f[0] for f in col)>8:
                    continue
                sides=[tile_features(gray,hsv,gem,x,mid+43*i) for x in (sx-43,sx+43) for i in range(-2,3)]
                if all(f[0]<220 and f[1]<=14 and f[3]<=4 and f[4]<=6 for f in sides):
                    hits.append((sum(f[1] for f in col),abs(mid-ty),mid,col))
            if hits and hits[-1][2]-hits[0][2]<=24:
                _,_,mid,col=min(hits)
                rect=(sx-21,mid-107,43,215)
                diagnostics.setdefault('plain_columns',[]).append((boxes[idx],ty,mid,col))
                anchored_cards[sx]=(rect,[(0,v) for v in range(5)],[])
                boxes[idx]=rect
                column_centers.append(mid)
    # 两张牌时，残缺竖条会拉偏中位数。只在完整邻牌和底边同时支持时重定位。
    if not column_centers and len(boxes)==2:
        for idx,(lx,ly,lw,lh) in enumerate(boxes):
            sx=min((121,362,603),key=lambda x:abs(x-lx-lw/2))
            px,py,pw,ph=boxes[1-idx]
            mid=round(py+ph/2)
            if not (sx not in anchored_cards and gem_regions[sx]<100 and
                    36<=lw<=53 and abs(lx+lw/2-sx)<=6 and 100<=lh<165 and
                    abs(px+pw/2-sx)>111 and abs(ph-round(ph/43)*43)<=4 and
                    abs(ly+lh-mid-86)<=5 and 810<=mid<=920 and mid+120<=len(gray)):
                continue
            col=[tile_features(gray,hsv,gem,sx,mid+dy) for dy in (-64,-21,22,65)]
            sides=[tile_features(gray,hsv,gem,sx+dx,mid+dy) for dx in (-43,43) for dy in (-64,-21,22,65)]
            ends=[tile_features(gray,hsv,gem,sx,mid+dy) for dy in (-107,108)]
            diagnostics.setdefault('white_column4',[]).append((sx,ty,mid,col,sides,ends))
            if (all(224<=m<=245 and 6<=sd<=22 and sat<45 and pct<=4 and 3<=edge<=16 for m,sd,sat,pct,edge in col)
                    and np.ptp([f[0] for f in col])<=8
                    and all(f[0]<221 and f[1]<=16 and f[3]<=4 and f[4]<=7 for f in sides+ends)):
                rect=(sx-21,mid-86,43,172)
                anchored_cards[sx]=(rect,[(0,v) for v in range(4)],[])
                boxes[idx]=rect
                ty=mid
                break
    if column_centers:
        ty=round(float(np.median(column_centers)))
        # 仅在已有五连提供中心时复核漏检单格，要求八邻域均为背景。
        for sx in (121,362,603):
            if any(abs(x0+ww/2-sx)<111 for x0,_,ww,_ in boxes) or gem_regions[sx]>=100:
                continue
            grid=[tile_features(gray,hsv,gem,sx+dx,ty+dy) for dy in (-43,0,43) for dx in (-43,0,43)]
            if not all(grid):
                continue
            m,sd,sat,pct,edge=grid[4]
            if (179<=m<=198 and 14<=sd<=32 and 75<=sat<=100 and pct<=4 and edge>=9
                    and all(f[0]<218 and f[1]<=14 and f[3]<=4 and f[4]<=6 for i,f in enumerate(grid) if i!=4)):
                rect=(sx-21,ty-21,43,43)
                anchored_cards[sx]=(rect,[(0,0)],[])
                boxes.append(rect)
                diagnostics.setdefault('blue_single',[]).append((sx,ty,grid))
    # 雪地会吞掉白块外沿，独立检测亮色实体，按槽位中心验证后才替换。
    for center in (121,362,603):
        if center in anchored_cards or gem[ty-107:ty+108,center-110:center+110].sum()>=100:
            continue
        local=[b for b in boxes if abs(b[0]+b[2]/2-center)<111]
        if len(local)==1 and local[0][2]>=30 and local[0][3]>=30:
            b=local[0]
            # 偶数列表格中心不与固定 5x5 采样对齐。先按原轮廓和实际格心复核，
            # 防止完整矩形被后续白色分支裁成单行或双格。
            audit=diagnostics.setdefault('grid_probes',{}).setdefault(center,[])
            try:
                hit=recover_grid(b,center,ty,lambda a,c:tile_features(gray,hsv,gem,a,c),audit)
            except ValueError as exc:
                return reject(f'{exc}，槽位 {center}')
            if hit:
                rect,cells,jewels=hit
                if expected and bd==expected[0] and expected[1] and tuple(sorted(cells)) not in expected[1]:
                    return reject(f'通用格点与剩余手牌冲突，槽位 {center}')
                diagnostics.setdefault('grid_recovered',{})[center]=(b,rect,cells,jewels)
                anchored_cards[center]=hit
                boxes=[q for q in boxes if abs(q[0]+q[2]/2-center)>=111]+[rect]
                continue
        if len(local)<=1:
            # 白冰上沿容易被裁掉，分别按底边和托盘中线复核，优先选纹理稳定的中心。
            candidates_y=[ty]
            diagonal_hint=False
            if local:
                lx,ly,lw,lh=local[0]
                rows=3 if 90<=lh<=135 and lw>=76 else 2 if 48<=lh<=89 and lw>=110 else 0
                cy=ly+lh-round(rows*21.5)
                if rows and abs(cy-ty)<=20:
                    candidates_y.insert(0,cy)
                if 35<=lw<=53 and 35<=lh<=53 and 16<=abs(lx+lw/2-center)<=26:
                    diagonal_hint=True
                    candidates_y.extend(round(ly+lh/2+shift) for shift in (-21.5,21.5) if abs(ly+lh/2+shift-ty)<=23)
            found=[]
            for cy in dict.fromkeys(candidates_y):
                samples=[tile_features(gray,hsv,gem,center+dx,cy+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
                elbow=white_elbow(samples)
                if elbow:
                    found.append(((center-64,cy-64,129,129),elbow))
                    continue
                # 反推中心恰好等于托盘中线时也要复核偏心单格。
                if not local or (not diagonal_hint and (cy==ty or not rows)):
                    continue
                cols=3 if rows==2 else 2 if not rows else 0
                if not cols:
                    continue
                rect=(round(center-21.5*cols),cy-43,43*cols,86)
                grid=[tile_features(gray,hsv,gem,rect[0]+22+43*u,rect[1]+22+43*v) for v in range(2) for u in range(cols)]
                if not all(grid):
                    continue
                cells=[(i%cols,i//cols) for i,f in enumerate(grid) if 224<=f[0]<=245 and 6<=f[1]<=21 and f[2]<42 and f[4]>=3]
                if any((i%cols,i//cols) not in cells and (f[0]>=216 or f[1]>11 or f[4]>5) for i,f in enumerate(grid)):
                    continue
                if (cols==2 and set(cells) in ({(0,0),(1,1)},{(1,0),(0,1)}) or
                        cols==3 and set(cells) in ({(1,0),(0,1),(1,1),(2,1)},{(0,0),(1,0),(2,0),(1,1)})):
                    found.append((rect,cells))
            if found and len({tuple(c) for _,c in found})==1:
                rect,cells=found[0]
                anchored_cards[center]=(rect,cells,[])
                boxes=[b for b in boxes if b not in local]+[rect]
                diagnostics.setdefault('white_grid',[]).append((center,ty,rect,cells))
                continue
        left=center-112
        mask=(gray[ty-108:ty+90,left:center+112]>219).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(mask)
        parts=[(left+int(u),ty-108+int(v),int(ww),int(hh)) for u,v,ww,hh,area in stats[1:]
               if area>=360 and ww>=21 and hh>=21]
        # 亮色相邻格可能粘连背景，直接比较槽位内所有候选网格的白格覆盖数。
        candidates=[]
        for cols in range(1,6):
            for rows in range(1,6):
                rect=(round(center-43*cols/2),round(ty-43*rows/2),43*cols,43*rows)
                q=plan.read_block(gray,rect,sd_min=3.7)
                if not q or q['w']!=cols or q['h']!=rows or not 224<q['ref']<245:
                    continue
                if all(224<q['means'][v][u]<245 and 3.7<=q['sds'][v][u]<8 for u,v in q['cells']):
                    candidates.append((q['n'],rect))
        if candidates:
            aligned=max(candidates)[1]
            boxes=[b for b in boxes if abs(b[0]+b[2]/2-center)>111]+[aligned]
            continue
        if not parts:
            continue
        rx=min(t[0] for t in parts); ry=min(t[1] for t in parts)
        right=max(t[0]+t[2] for t in parts); bottom=max(t[1]+t[3] for t in parts)
        if abs((rx+right)/2-center)>9 or abs((ry+bottom)/2-ty)>12:
            continue
        ww=43*round((right-rx)/43); hh=43*round((bottom-ry)/43)
        if not ww or not hh:
            continue
        aligned=(round(center-ww/2),round(ty-hh/2),ww,hh)
        white=plan.read_block(gray,aligned,sd_min=4.6)
        if (white and white['ref']>222 and white['w']==white['pc'] and white['h']==white['pr']
                and all(white['means'][r][c]>220 for c,r in white['cells'])):
            boxes=[b for b in boxes if abs(b[0]+b[2]/2-center)>111]+[aligned]
    # 边槽竖五连可能与底部按钮粘连，整块被轮廓过滤器丢弃。
    # 不依赖已有轮廓：要求五个中心同色同纹理、重复冰纹、两侧无同类格。
    for sx in (121,362,603):
        if any(abs(x0+ww/2-sx)<111 for x0,_,ww,_ in boxes):
            continue
        rect=(round(sx-21.5),ty-107,43,215)
        if len(gray)<ty+108:
            continue
        probe=plan.read_block(gray,rect,ratio=.95,sd_min=3.7)
        if not probe or probe['n']!=5:
            continue
        means=np.array(probe['means']).ravel()
        texture=np.array(probe['sds']).ravel()
        if min(means)<175 or np.ptp(means)>7 or np.ptp(texture)>3 or max(texture)>14:
            continue
        patches=[gray[cy-12:cy+12,sx-12:sx+12] for cy in range(ty-86,ty+87,43)]
        if any(cv2.matchTemplate(t,patches[0],cv2.TM_CCOEFF_NORMED)[0,0]<.55 for t in patches[1:]):
            continue
        adjacent=[gray[cy-10:cy+10,col-10:col+10] for col in (sx-43,sx+43) for cy in range(ty-86,ty+87,43)]
        if any(abs(patch.mean()-means.mean())<7 and abs(patch.std()-texture.mean())<2 for patch in adjacent):
            continue
        boxes.append(rect)
    # 专有规则未确认的槽位：使用实测宝石重建，不使用预期形状补牌。
    if trace_sink:diagnostics['anchor_scan']=dict(ty=ty,anchors=slot_anchors)
    for sx,anchors in slot_anchors.items():
        if sx in anchored_cards or not anchors:continue
        local=[b for b in boxes if abs(b[0]+b[2]/2-sx)<111]
        if len(local)>1:continue
        source=local[0] if local else None
        try:
            sample=lambda u,v:tile_features(gray,hsv,gem,u,v)
            book=getattr(vision,'recovery',None);level=getattr(vision,'key',None)
            repair=recovery.diagonal_glint(source,sx,ty,anchors,sample,tile_kind,
                lambda u,v:gem[v+12:v+20,u-15:u+15].mean()<.08,book,level)
            if not repair:
                audit=diagnostics.setdefault('adaptive_probes',{}).setdefault(sx,[]) if trace_sink else None
                repair=recovery.reconstruct(source,sx,ty,anchors,sample,tile_kind,grid_shape,book,level,audit)
                if not repair:
                    repair=recovery.blue_snow(source,sx,ty,anchors,sample,tile_kind,book,level,audit)
                if not repair and len(boxes)==1:
                    repair=recovery.white_column(source,sx,ty,anchors,sample,tile_kind,book,level,audit)
        except ValueError as exc:
            return reject(f'{exc}，槽位 {sx}')
        if not repair:continue
        rect,cells,jewels,info=repair
        if expected and bd==expected[0] and expected[1] and tuple(sorted(cells)) not in expected[1]:
            return reject(f'自适应纠错与余牌冲突，槽位 {sx}')
        if source:boxes.remove(source)
        boxes.append(rect)
        anchored_cards[sx]=(rect,cells,jewels)
        recovered[sx]=info
        diagnostics.setdefault('adaptive',{})[sx]=(source,rect,info)
    boxes.sort()
    diagnostics['boxes']=boxes
    def slot_grid(sx,mid):
        return [tile_features(gray,hsv,gem,sx+dx,mid+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
    grids={}
    if trace_sink and (len(boxes)!=3 or expected is not None):
        grids={sx:slot_grid(sx,ty) for sx in (121,362,603)}
        diagnostics['slots']=list(grids.values())
    if not 1 <= len(boxes) <= 3:
        return reject(f'托盘检测到 {len(boxes)} 个轮廓：{boxes}')
    ps=[]
    for b in boxes:
        bx,by,bw,bh=b
        # 白色手牌上沿容易和雪地融在一起。只对贴近已知槽位的短轮廓补齐。
        sx=min((121,362,603),key=lambda z:abs(z-bx-bw/2))
        if (len(boxes)==1 and sx not in anchored_cards and 35<=bh<=79 and 55<=bw<=136
                and abs(bx+bw/2-sx)<=50):
            # 蓝冰边缘的零散高饱和像素不是宝石。保留连通域、格心和框外检查。
            hits=[]
            audit=dict(mid=ty,peak=gem_regions[sx],pixels=int(gem[ty-107:ty+108,sx-110:sx+110].sum()),candidates=[])
            diagnostics['short_grid']=audit
            for mid in (ty,ty-21,ty+21):
                grid=grids[sx] if mid==ty and sx in grids else slot_grid(sx,mid)
                shape=blue_short_elbow(grid)
                audit['candidates'].append((mid,shape))
                if gem_regions[sx]>=100:
                    continue
                if not shape:
                    continue
                top,cells=shape
                cy=mid+(top-2)*43+21
                if abs(cy-ty)>24:
                    continue
                if abs(bw-129)<=6 and 58<=bh<=79:
                    cy=by+43 if cells[2][1]==0 else by+bh-43
                if abs(cy-ty)<=24:
                    hits.append(((sx-64,cy-43,129,86),cells))
            if hits and len({tuple(c) for _,c in hits})==1:
                rect,cells=hits[0]
                if expected and bd==expected[0] and expected[1] and tuple(sorted(cells)) not in expected[1]:
                    return reject('蓝色四格 L 与剩余手牌不符')
                diagnostics['blue_short_elbow']=(b,rect,cells)
                anchored_cards[sx]=(rect,cells,[])
                b=rect; bx,by,bw,bh=b; ty=by+43
        if len(boxes)==1 and 99<=bh<=115 and abs(bw-129)<=6 and sx not in anchored_cards:
            samples=[tile_features(gray,hsv,gem,sx+dx,ty+dy) for dy in (-86,-43,0,43,86) for dx in (-86,-43,0,43,86)]
            hit=clipped_elbow(b,sx,ty,samples)
            if hit:
                rect,cells=hit
                if expected and bd==expected[0] and expected[1] and tuple(sorted(cells)) not in expected[1]:
                    return reject('深蓝大 L 与剩余手牌不符')
                diagnostics['elbow_recovered']=(b,rect,cells)
                b=rect; bx,by,bw,bh=b; ty=by+64
                anchored_cards[sx]=(rect,cells,[])
        if sx not in anchored_cards and (bw%43 in range(7,31) or bh%43 in range(7,31)):
            audit=diagnostics.setdefault('grid_probes',{}).setdefault(sx,[])
            try:
                hit=recover_grid(b,sx,ty,lambda a,c:tile_features(gray,hsv,gem,a,c),audit)
            except ValueError as exc:
                return reject(f'{exc}，槽位 {sx}')
            if hit:
                rect,cells,jewels=hit
                if expected and bd==expected[0] and expected[1] and tuple(sorted(cells)) not in expected[1]:
                    return reject(f'通用格点与剩余手牌冲突，槽位 {sx}')
                diagnostics.setdefault('grid_recovered',{})[sx]=(b,rect,cells,jewels)
                anchored_cards[sx]=hit
                b=rect; bx,by,bw,bh=b
        # 缩放后弱边缘可能整行丢失。以槽位为中心，独立检查深蓝实体格。
        # 宝石跨越完整外框的行列时，邻槽残框造成的中心漂移不应触发灰度重裁。
        anchors_here=slot_anchors[sx]
        full_span=(len(anchors_here)>=2 and abs(bw-round(bw/43)*43)<=5 and abs(bh-round(bh/43)*43)<=5
                   and all(abs(edge-target)<=7 for edge,target in (
                       (min(a for a,_ in anchors_here),bx+21),(max(a for a,_ in anchors_here),bx+bw-22),
                       (min(b for _,b in anchors_here),by+21),(max(b for _,b in anchors_here),by+bh-22))))
        if sx not in anchored_cards and not full_span and (abs(by+bh/2-ty)>10 or abs(bh-43*round(bh/43))>12):
            sizes=[]
            for cols in range(1,6):
                for rows in range(1,6):
                    rect=(round(sx-21.5*cols),round(ty-21.5*rows),43*cols,43*rows)
                    q=plan.read_block(gray,rect,ratio=.95,sd_min=6)
                    if not q or (q['w'],q['h'])!=(cols,rows):
                        continue
                    # 深蓝候选不能裁掉原框内已确认的宝石中心。
                    rx,ry,rw,rh=rect
                    if any(not (rx<=ax<rx+rw and ry<=ay<ry+rh) for ax,ay in slot_anchors[sx]):
                        continue
                    if all(179<=q['means'][v][u]<=192 and 7<=q['sds'][v][u]<=13 for u,v in q['cells']):
                        sizes.append((q['n'],rect))
            if sizes and max(sizes)[0]>=2:
                b=max(sizes)[1]
                bx,by,bw,bh=b
        # 宝石斜双格可能仅检测到一端。两对角必须分别为宝石与冰纹，另两格平滑。
        if sx not in anchored_cards and 38<=bw<84 and 38<=bh<84:
            flags=[]
            for yy in (ty-21,ty+22):
                for xx in (sx-21,sx+22):
                    crop=gray[yy-10:yy+10,xx-10:xx+10]
                    if gem[yy-10:yy+10,xx-10:xx+10].mean()>.2 and crop.std()>12:
                        flags.append('G')
                    elif 175<crop.mean()<244 and 5<crop.std()<14:
                        flags.append('I')
                    elif crop.std()<4.6:
                        flags.append('.')
                    else:
                        flags.append('?')
            if ''.join(flags) in ('.IG.','.GI.','G..I','I..G'):
                b=(sx-43,ty-43,86,86)
                bx,by,bw,bh=b
        tw,th=43*round(bw/43),43*round(bh/43)
        # 单边残缺接近半格时，要求另一边对齐，且两档纹理都支持完整外框。
        aligned=(round(sx-tw/2),round(ty-th/2),tw,th)
        gap=max(tw-bw,th-bh)
        if (sx not in anchored_cards and abs(bx+bw/2-sx)<=12 and abs(by+bh/2-ty)<=12
                and -4<=tw-bw<=21 and -4<=th-bh<=21 and gap>6):
            ax,ay,_,_=aligned
            anchored=(min(abs(bx-ax),abs(bx+bw-ax-tw))<=5 and
                      min(abs(by-ay),abs(by+bh-ay-th))<=5)
            if gap>=20 or abs(bx+bw/2-sx)>10 or abs(by+bh/2-ty)>10:
                q1,q2=[plan.read_block(gray,aligned,sd_min=t) for t in (4.6,5.0)]
                if not (anchored and q1 and q2 and q1['cells']==q2['cells']
                        and q1['w']*43==tw and q1['h']*43==th):
                    return reject(f'残缺轮廓未通过双阈值复核 {b}')
            b=aligned
            bx,by,bw,bh=b
        # 已逐格验证的残缺大 L 不再交给原灰度轮廓二次裁剪。
        p=None if sx in anchored_cards else plan.read_block(gray,b,sd_min=4.6)
        if p and p['ref']>224:
            p=plan.read_block(gray,b,ratio=.95,sd_min=3.7)
        elif p and 196<=p['ref']<=206:
            # 浅蓝块内各格亮度接近；剔除雪地纹理形成的虚格。
            p=plan.read_block(gray,b,ratio=.965,sd_min=5.5)
        elif p and 175<=p['ref']<196:
            # 深蓝冰块纹理强，过滤亮度接近的雪地，并对齐槽位独立复核。
            p=plan.read_block(gray,b,ratio=.95,sd_min=6.0)
            if p and abs(bx+bw/2-sx)<=4 and abs(by+bh/2-ty)<=4:
                grid=plan.read_block(gray,aligned,ratio=.95,sd_min=6.0)
                if grid and grid['cells']!=p['cells']:
                    return reject(f'深蓝手牌轮廓与槽位采样不一致 {b}')
        # 宝石格不能按灰度剔除。保留原轮廓坐标，防止缺失首行后被归一化错位。
        cols,rows=round(bw/43),round(bh/43)
        if 1<=cols<=5 and 1<=rows<=5:
            gems=[]
            plain=[]
            for v in range(rows):
                for u in range(cols):
                    cx=round(bx+(u+.5)*bw/cols); cy=round(by+(v+.5)*bh/rows)
                    patch=gray[cy-11:cy+11,cx-11:cx+11]
                    if gem[cy-11:cy+11,cx-11:cx+11].mean()>.18 and patch.std()>12:
                        gems.append((u,v))
                    elif patch.mean()>175 and 4.6<=patch.std()<15:
                        plain.append((u,v))
            if sx in anchored_cards:
                rect,full,gems=anchored_cards[sx]
                plain=[cell for cell in full if cell not in gems]
            if (cols==rows==3 and sx not in anchored_cards and (len(gems),len(plain)) in ((2,4),(3,3))
                    and abs(bw-129)<=5 and abs(bh-129)<=5):
                grid=[tile_features(gray,hsv,gem,round(bx+(u+.5)*bw/3),round(by+(v+.5)*bh/3))
                      for v in range(3) for u in range(3)]
                corrected=snow_corner_elbow(grid,plain,gems)
                if corrected:
                    diagnostics.setdefault('snow_corner_elbow',[]).append((b,grid,plain,corrected))
                    plain=corrected
                    anchored_cards[sx]=(b,plain+gems,gems)
            # 对角双宝石：雪花会抬高空角的纹理方差。两空角都必须是低饱和雪地，
            # 且不存在冰砖底边；不能仅凭两颗宝石排除真实的 L 形或方块。
            if (cols==rows==2 and len(gems)==2 and sx not in anchored_cards and
                    gems[0][0]!=gems[1][0] and gems[0][1]!=gems[1][1]):
                snow=[]
                for u,v in {(0,0),(1,0),(0,1),(1,1)}-set(gems):
                    cx=round(bx+(u+.5)*bw/2); cy=round(by+(v+.5)*bh/2)
                    region=np.s_[cy-11:cy+11,cx-11:cx+11]
                    snow.append(np.median(gray[region])<190 and hsv[region][:,:,1].mean()<74
                                and gem[region].mean()<.04 and gem[cy+12:cy+20,cx-15:cx+15].mean()<.08)
                if all(snow):
                    plain=[]
                    anchored_cards[sx]=(b,gems,gems)
            if gems or (sx in anchored_cards and not anchored_cards[sx][2]):
                cells=sorted(gems+plain,key=lambda t:(t[1],t[0]))
                if min(u for u,v in cells)!=0 or min(v for u,v in cells)!=0:
                    return reject('宝石轮廓边缘不完整')
                p=dict(cells=cells,n=len(cells),pc=cols,pr=rows,w=max(u for u,v in cells)+1,
                       h=max(v for u,v in cells)+1,box=b,ref=200,gems=gems)
        if sx in anchored_cards:
            p['anchored']=True
            if sx in recovered:p['recovery']=recovered[sx]
        # 不允许托盘中清晰可见的宝石落在识别框之外。
        outside=int(gem[ty-107:ty+108,sx-110:sx+110].sum())-int(
            gem[max(ty-107,by):min(ty+108,by+bh),max(sx-110,bx):min(sx+110,bx+bw)].sum())
        if outside>100:
            diagnostics['outside_gem_pixels']=(sx,b,outside)
            return reject(f'手牌轮廓遗漏宝石，槽位 {sx}')
        # 有宝石证据时不允许旧预期通过纯灰度候选覆盖真实形状。
        if (expected and bd==expected[0] and len(boxes)==1 and sum(expected[1].values())==1
                and sx not in anchored_cards and not (p and p.get('gems'))):
            wanted=next(iter(expected[1]))
            if not p or tuple(sorted(p['cells']))!=wanted:
                alternatives=[plan.read_block(gray,b,sd_min=t) for t in (3.8,4.1,5.0,5.4)]
                hits=[q for q in alternatives if q and tuple(sorted(q['cells']))==wanted]
                if len(hits)>=2:
                    p=hits[0]
        if not p or p['ref']<170 or abs(by+bh/2-ty)>23:
            return reject(f'手牌亮度、纹理或高度异常 {b}')
        if (p['w'],p['h'])!=(p['pc'],p['pr']) or max(p['w'],p['h'])>5:
            return reject(f'轮廓与形状不一致 {b} {p["cells"]}')
        if abs(bw-43*p['w'])>12 or abs(bh-43*p['h'])>12:
            return reject(f'格子尺寸异常 {b}')
        if vision is not None:
            vision.inspect(p,gray,hsv,gem,b,sx,ty)
        if not valid_shape(p['cells'],p['w'],p['h']) or not set(p.get('gems',[]))<=set(p['cells']):
            diagnostics['invalid_piece']=dict(box=b,cells=p['cells'],gems=p.get('gems',[]),ty=ty,
                samples=[(u,v,tile_features(gray,hsv,gem,round(bx+(u+.5)*bw/cols),round(by+(v+.5)*bh/rows)))
                         for v in range(rows) for u in range(cols)])
            return reject(f'手牌结构异常，存在孤立格、缺行或遗漏宝石 {b}')
        if any(abs(q['box'][0]+q['box'][2]/2-sx)<111 for q in ps):
            return reject(f'同槽位重复手牌 {sx}')
        # 必须抓到实体格，不能抓 L 形的空心位置。
        c,r=min(p['cells'],key=lambda t:(2*t[0]+1-p['w'])**2+(2*t[1]+1-p['h'])**2)
        p['points']={(u,v):(round(x+(bx+(u+.5)*bw/p['w'])/scale),
                            round(y+(by+(v+.5)*bh/p['h'])*h/725)) for u,v in p['cells']}
        p['src']=p['points'][c,r]
        ps.append(p)
    if trace_sink:
        trace('vision',**diagnostics,actual=snapshot((bd,ps,box)))
    return bd,ps,box


def signature(st):
    bd,ps,box=st
    return bd,[(p['src'],p['cells']) for p in ps],box


class History:
    """最近100手，每手3个5x5位图。只存形状，不存截图或时间。"""
    def __init__(self):
        self.hands=[]

    def scorer(self):
        # 不足10手先积累；按出现次数加权，最多考虑12种常见形状。
        if len(self.hands)<10:
            return None
        from functools import lru_cache
        counts=Counter(m for h in self.hands for m in h)
        patterns=[]
        for mask,n in counts.most_common(12):
            cells=[(i%5,i//5) for i in range(25) if mask>>i&1]
            bits=sum(1<<(8*y+x) for x,y in cells)
            poses=[bits<<(8*r+c) for r in range(8-max(y for x,y in cells))
                   for c in range(8-max(x for x,y in cells))]
            patterns.append((poses,n))

        @lru_cache(maxsize=512)
        def score(bits):
            penalty=0
            for poses,n in patterns:
                free=0
                for pos in poses:
                    if not bits&pos:
                        free+=1
                        if free==3:
                            break
                penalty+=n*(3-free)
            return -120*penalty/(3*len(self.hands))
        return lambda board: score(sum(v<<i for i,v in enumerate(v for row in board for v in row)))


def bits(board):
    return sum(int(v) << (8*y+x) for y,row in enumerate(board) for x,v in enumerate(row))


class LiveMemory:
    """每条为关卡、已核验盘面、后续结果和可选手牌。全关共享固定容量。"""
    limit=LIVE_LIMIT
    def __init__(self,path,level=None):
        import struct
        self.path=path
        self.level=level
        self.fmt=struct.Struct('<QQBIII')
        self.records=[]
        if path.exists():
            if path.stat().st_size>self.limit*self.fmt.size or path.stat().st_size%self.fmt.size:
                raise SystemExit('实盘经验文件异常，未覆盖')
            self.records=list(self.fmt.iter_unpack(path.read_bytes()))
        self.key=None
        self.last=None
        self.history=History()
        for _,_,outcome,*hand in self.records:
            if outcome>2 or (any(hand) and not all(0<m<1<<25 for m in hand)):
                raise SystemExit('经验记录损坏，未覆盖')

    def begin(self,board):
        self.key=self.level if self.level is not None else bits(board)
        self.latest=None
        self.last=None
        self.refresh()
        print(f'实盘分组 {self.key:016x}，有效手牌 {len(self.history.hands)}，失败样本 {sum(self.loss.values())}',flush=True)

    def refresh(self):
        rows=[r for r in self.records if r[0]==self.key]
        self.history.hands=[r[3:] for r in rows if r[3]][-100:]
        self.loss=Counter(r[1] for r in rows if r[2]==2)
        self.safe=Counter(r[1] for r in rows if r[2]==1)

    def store(self,state,outcome,hand=(0,0,0)):
        rows=(self.records+[(self.key,state,outcome,*hand)])[-self.limit:]
        tmp=self.path.with_suffix('.bin.tmp')
        tmp.write_bytes(b''.join(self.fmt.pack(*r) for r in rows))
        tmp.replace(self.path)
        self.records=rows
        self.refresh()

    def verified(self,board,completed):
        current=bits(board)
        if completed:
            masks=tuple(sum(1<<(5*y+x) for x,y in p['cells']) for p in completed)
            # 上次整手结束后又完整走过一手，作为存活反例。
            self.store(self.last if self.last is not None else current,1 if self.last is not None else 0,masks)
            self.last=current
        self.latest=current

    def finish(self,loss):
        # 只回溯已核验状态，不将未确认的最后一次拖动当作实际盘面。
        if self.key is not None and self.latest is not None:
            state=self.last if self.last is not None else self.latest
            self.store(state,2 if loss else 1)
            print('已记录真实失败前的盘面' if loss else '已记录通关前的盘面',flush=True)
            del self.latest
        self.key=self.last=None

    def scorer(self):
        hand_score=self.history.scorer()
        if not self.loss:
            return hand_score
        # 随机发牌可能造成偶发失败，使用平滑计数与存活反例，只软扣分。
        from functools import lru_cache
        @lru_cache(maxsize=512)
        def risk(b):
            bad=good=0
            for old,n in self.loss.items():
                d=(old^b).bit_count()
                if d<=6:
                    bad+=n*(7-d)/7
            if not bad:
                return 0
            for old,n in self.safe.items():
                d=(old^b).bit_count()
                if d<=6:
                    good+=n*(7-d)/7
            return 240*bad/(3+bad+good)
        return lambda bd:(hand_score(bd) if hand_score else 0)-risk(bits(bd))


def choose(bd,ps,history=None):
    bonus=history.scorer() if history else None
    # 整手放不下时尽量多放，绝不据此直接判负。
    for n in range(len(ps),0,-1):
        candidates=[]
        for ids in combinations(range(len(ps)),n):
            score,moves=plan.plan(bd,[ps[i] for i in ids],beam=80,future_bonus=bonus if n==len(ps) else None)
            if moves:
                k,c,r,lines=moves[0]
                candidates.append((score,ids[k],c,r,lines))
        if candidates:
            return max(candidates)[1:]
    return None


def target(box,p,c,r):
    x,y,w,h=box
    # 实测拖动时预览中心比鼠标高约1.8格，终点对应外接矩形中心。
    return (round(x+w*(.02+.12*(c+p['w']/2))),
            round(y+h*(.02+.12*(r+p['h']/2+1.8))))


def matches(st,expected):
    bd,ps,_=st
    board,left=expected
    return bd==board and (shapes(ps)==left if left else len(ps)==3)


def action(words,can_start=False):
    text=''.join(words)
    if any(t in text for t in ('通关成功','挑战成功','挑战胜利','恭喜通关','关卡胜利')):
        return 'win'
    if any(t in text for t in ('购买','支付','消耗','钻石','元宝','不足','充值','花费')):
        return None
    import re
    if can_start and '开始挑战' in words and re.search(r'剩余挑战次数[:：]?([1-9]\d*)',text):
        return '开始挑战'
    if any(t in text for t in ('挑战失败','闯关失败','游戏失败','关卡失败','无处放置')):
        for label in ('重新挑战','再来一次','再来一局','重新开始','退出'):
            if label in words:
                return label
    return None


class Desktop:
    def __init__(self):
        import sgbhsd_bot as win
        self.win=win
        win.dpi_aware()
        self.u=ctypes.windll.user32
        hint='三国冰河时代'
        import game_window as windows
        self.windows=windows
        self.hwnd,self.mode=windows.select_game()
        if not self.hwnd:
            # 不遍历点击其他页面，仅选中标题匹配的浏览器标签。
            from pywinauto import Desktop as UI
            matches=[]
            for wnd in UI(backend='uia').windows(class_name='Chrome_WidgetWin_1'):
                if not any(s in wnd.window_text() for s in ('Edge','Chrome')):
                    continue
                for tab in wnd.descendants(control_type='TabItem'):
                    if hint in tab.window_text():
                        matches.append((wnd,tab))
            if len(matches)!=1:
                raise SystemExit('没有唯一匹配的游戏标签，请在 Edge 或 Chrome 打开三国冰河时代')
            wnd,tab=matches[0]
            self.hwnd=wnd.handle
            win.activate(self.hwnd)
            tab.iface_selection_item.Select()
        win.activate(self.hwnd)
        if self.mode=='wechat' and self.u.GetForegroundWindow()!=self.hwnd:
            from pywinauto import Desktop as UI
            UI(backend='win32').window(handle=self.hwnd).set_focus()
        if self.mode=='web' and not self.u.IsZoomed(self.hwnd):
            self.u.ShowWindow(self.hwnd,3)
        self.box=win.client_box(self.hwnd)
        for _ in range(12):
            time.sleep(.25)
            current=win.client_box(self.hwnd)
            if current==self.box and self.u.GetForegroundWindow()==self.hwnd:
                break
            self.box=current
        self.guard()
        self.frame=self.windows.frame_size(self.mode,*self.box[2:])
        trace('window',mode=self.mode,client=self.box,frame=self.frame)
        print('已定位微信小程序' if self.mode=='wechat' else '已定位网页版','客户区',self.box,'识别尺寸',self.frame,'F9 停止',flush=True)

    def guard(self):
        if getattr(self,'cancel',None) and self.cancel.is_set():
            raise SystemExit('已停止')
        if time.time() >= getattr(self,'stop_at',float('inf'))-3:
            raise SystemExit('到达截止保护时间，停止操作')
        if self.u.GetAsyncKeyState(0x78)&0x8001:
            raise SystemExit('F9 已停止')
        if (self.hwnd!=self.u.GetForegroundWindow() or self.windows.kind(self.hwnd)!=self.mode
            or self.win.client_box(self.hwnd)!=self.box):
            raise SystemExit('游戏不在前台、标题不匹配或窗口移动，停止')

    def capture(self):
        self.guard()
        x,y,w,h=self.box
        im=ImageGrab.grab((x,y,x+w,y+h),all_screens=True)
        self.guard()
        bgr=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        return bgr if self.frame==(w,h) else cv2.resize(bgr,self.frame,interpolation=cv2.INTER_LINEAR)

    def ensure_fullscreen(self):
        self.guard()
        if self.mode!='wechat':
            return
        if self.windows.fullscreen(self.hwnd,self.box):
            print('微信已全屏，跳过切换',flush=True)
            return
        x,y,w,h=self.box
        width=min(w,540)
        def icon():
            self.guard()
            strip=ImageGrab.grab((x+w-width,y,x+w,y+126),all_screens=True)
            return self.windows.fullscreen_icon(np.asarray(strip))
        pt=icon()
        time.sleep(.15)
        if not pt or icon()!=pt:
            raise SystemExit('未识别全屏按钮，请手动全屏后按 F8')
        print('已确认微信全屏按钮，正在切换…',flush=True)
        self.frame=(w,h)
        self.send((w-width+pt[0],pt[1]))
        stable_count=0
        for _ in range(24):
            self.box=self.win.client_box(self.hwnd)
            self.guard()
            stable_count=stable_count+1 if self.windows.fullscreen(self.hwnd,self.box) else 0
            if stable_count>=4:
                self.frame=self.windows.frame_size(self.mode,*self.box[2:])
                trace('window',mode=self.mode,client=self.box,frame=self.frame,fullscreen=True)
                print('微信已切换全屏',self.box,'识别尺寸',self.frame,flush=True)
                return
            time.sleep(.2)
        raise SystemExit('未确认微信全屏，请手动全屏后按 F8')

    def send(self,src,dst=None):
        x,y,w,h=self.box
        src=self.windows.physical(src,(w,h),self.frame)
        dst=self.windows.physical(dst,(w,h),self.frame)
        if self.mode=='wechat':
            gui=self.windows.gui
            for a,b in (src,dst or src):
                if gui.GetAncestor(gui.WindowFromPoint((x+a,y+b)),2)!=self.hwnd:
                    raise SystemExit('微信游戏窗口被遮挡，已停止')
        trace('input_target',mode=self.mode,origin=(x,y),src=src,dst=dst)
        self.guard()
        if self.u.GetAsyncKeyState(1)&0x8000:
            raise SystemExit('鼠标正被占用')
        self.win.mouse_to(x+src[0],y+src[1])
        time.sleep(.08)
        self.guard()
        self.win._send(self.win.MOUSEEVENTF_LEFTDOWN)
        try:
            time.sleep(.07)
            if dst:
                for i in range(1,21):
                    self.guard()
                    self.win.mouse_to(x+src[0]+(dst[0]-src[0])*i/20,y+src[1]+(dst[1]-src[1])*i/20)
                    time.sleep(.018)
            time.sleep(.09)
        finally:
            self.win._send(self.win.MOUSEEVENTF_LEFTUP)
        time.sleep(.75)


def reward_colors(im):
    # 仅用于提前转入 OCR，不作为点击依据。左右按钮分别为蓝、绿。
    h,w=im.shape[:2]
    for sign in (-1,1):
        cx=int(w/2+sign*.11*h)
        roi=im[int(.84*h):int(.935*h),max(0,cx-int(.08*h)):cx+int(.08*h)]
        if not roi.size:
            return False
        b,g,r=cv2.split(roi.astype(np.int16))
        mask=(g>120)&(g>r+40)&((b>g+15) if sign<0 else (g>b+45))
        if mask.mean()<.16:
            return False
    return True


def next_button(im,words):
    text=''.join(words)
    if any(t in text for t in ('购买','支付','消耗','钻石','元宝','不足','充值','花费','失败')):
        return None
    if not all(len(words.get(t,()))==1 for t in ('获得奖励','返回主页','下一关')):
        return None
    x,y=words['下一关'][0]
    lx,ly=words['返回主页'][0]
    h,w=im.shape[:2]
    if not (lx<w/2<x and abs(ly-y)<.03*h and .65*h<y<.97*h and words['获得奖励'][0][1]<y):
        return None
    dx,dy=int(.065*h),int(.02*h)
    b,g,r=cv2.split(im[y-dy:y+dy,x-dx:x+dx].astype(np.int16))
    if ((g>120)&(g>r+40)&(g>b+45)).mean()>.35:
        return x,y
    return None


def result(desktop,ocr,can_start,memory=None,*,resuming=False):
    # 奖励浮层出现时按钮仍可能移动；只重试识别，不重试点击。
    previous=None
    why=[]
    for attempt in range(6):
        im=desktop.capture()
        if not reward_colors(im):
            if not why and not getattr(desktop,'reward_pending',False):
                return ordinary_result(desktop,ocr,can_start,memory,resuming=resuming)
            previous=None
            why.append('奖励页颜色暂时消失')
        else:
            h,w=im.shape[:2]
            x=max(0,(w-int(.65*h))//2)
            rows,_=ocr(im[:,x:w-x].copy())
            desktop.guard()
            words={}
            for poly,text,conf in rows or []:
                text=''.join(text.split())
                if any(k in text for k in ('购买','支付','消耗','钻石','元宝','不足','充值','花费','失败')):
                    raise SystemExit('奖励页出现消费或失败提示，停止点击')
                if conf>.9:
                    cx,cy=np.mean(poly,axis=0)
                    words.setdefault(text,[]).append((round(cx)+x,round(cy)))
            pt=next_button(im,words)
            trace('reward',attempt=attempt+1,button=pt,labels={t:words.get(t) for t in ('获得奖励','返回主页','下一关')})
            if pt and previous and max(abs(a-b) for a,b in zip(pt,previous))<=max(4,round(h*.008)):
                # OCR 有延时，再核对最新一帧的双按钮颜色及原位置。
                now=desktop.capture()
                if reward_colors(now) and next_button(now,words)==pt:
                    if memory:
                        memory.finish(False)
                    return '下一关',pt
            previous=pt
            why.append({t:words.get(t,[]) for t in ('获得奖励','返回主页','下一关')})
        print('奖励页复核',attempt+1,'/6',why[-1],flush=True)
        time.sleep(.35)
    if getattr(desktop,'cp',None):
        desktop.cp.fault(['未确认下一关按钮',why])
    raise SystemExit('奖励页连续复核仍未确认下一关，保留断点，不点击')


def ordinary_result(desktop,ocr,can_start,memory=None,*,resuming=False):
    # 只在看不到有效棋盘时检查结算页，两次文字及位置一致才点击。
    previous=None
    for _ in range(2):
        im=desktop.capture()
        if not reward_colors(im) and recognize(im):
            return None,None
        h,w=im.shape[:2]
        x=max(0,(w-int(.65*h))//2)
        rows,_=ocr(im[:,x:w-x].copy())
        words={}
        for poly,text,conf in rows or []:
            if conf>.9:
                cx,cy=np.mean(poly,axis=0)
                words.setdefault(''.join(text.split()),[]).append((round(cx)+x,round(cy)))
        failed=any(t in ''.join(words) for t in ('挑战失败','闯关失败','游戏失败','关卡失败','无处放置'))
        allowed=can_start and not failed and not any(t in ''.join(words) for t in ('获得奖励','下一关','返回主页'))
        label=action(words,allowed)
        trace('ocr',action=label,can_start=allowed,resuming=resuming,labels={t:words[t] for t in words if t in ('开始挑战','重新挑战','退出','下一关','挑战失败','获得奖励','返回主页') or '剩余挑战次数' in t})
        if label=='win' and failed:
            return None,None
        next_pt=next_button(im,words)
        if next_pt:
            current=('下一关',next_pt)
        elif label=='win':
            current=('win',None)
        elif failed and (not can_start or resuming):
            # 失败确认与重开权限分离；没有免费按钮也可学习，绝不点击未知选项。
            pt=words[label][0] if label and len(words[label])==1 else None
            current=(label,pt) if pt and pt[1]>=h*.45 else ('loss',None)
        elif can_start and label=='开始挑战' and len(words[label])==1 and words[label][0][1]>=h*.45:
            current=(label,words[label][0])
        else:
            return None,None
        if previous and current!=previous:
            if (current[0]!=previous[0] or not current[1] or not previous[1]
                    or max(abs(a-b) for a,b in zip(current[1],previous[1]))>4):
                return None,None
        previous=current
        time.sleep(.2)
    desktop.guard()
    if previous[0] in ('win','下一关'):
        if memory:
            memory.finish(False)
        if previous[0]=='win':
            raise SystemExit('已通关，但未确认下一关按钮，停止')
    if memory and failed:
        memory.finish(True)
    return previous if previous[1] else (None,None)


def same_view(a,b):
    if not a or not b or a[0]!=b[0] or len(a[1])!=len(b[1]):
        return False
    def near(u,v):
        return all(abs(x-y)<=3 for x,y in zip(u,v))
    if any(p.get('recovery') for p in a[1]+b[1]):
        if any(p.get('recovery')!=q.get('recovery') or set(p.get('gems',()))!=set(q.get('gems',()))
               or not near(p['box'],q['box']) for p,q in zip(a[1],b[1])):return False
    return near(a[2],b[2]) and all(p['cells']==q['cells'] and near(p['src'],q['src'])
                                    for p,q in zip(a[1],b[1]))


import json
import hashlib
from collections import deque


def atomic(path,data):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def cards(ps):
    return [p['cells'] for p in ps or []]


def unpack_cards(rows):
    out=[]
    for row in rows:
        cells=list(map(tuple,row))
        out.append(dict(cells=cells,w=1+max(x for x,y in cells),h=1+max(y for x,y in cells)))
    return out


def memory_id(history):
    if history:
        return hashlib.sha256(b''.join(history.fmt.pack(*r) for r in history.records)).hexdigest()


class Checkpoint:
    def __init__(self,path):
        self.path=path
        self.data={}
        self.frames=deque(maxlen=3)
        self.before_tray=None
        self.seen=None
        self.box=None

    def load(self,args):
        if not self.path.exists() or args.fresh:
            return False
        try:
            d=json.loads(self.path.read_bytes())
            if d=={}:
                return False
            if not isinstance(d,dict) or len(d['board'])!=8 or any(len(row)!=8 for row in d['board']):
                raise ValueError
            if not 1<=len(d['pieces'])<=3 or len(d['batch']) not in (0,3):
                raise ValueError
            if d['phase'] in ('sending','sent'):
                old=unpack_cards(d['pieces'])
                piece=old.pop(d['index'])
                if (shapes(old)!=shapes(unpack_cards(d['left'])) or not any(
                        plan.apply(d['board'],piece['cells'],c,r)[0]==d['predicted']
                        for c,r in plan.all_moves(d['board'],piece))):
                    raise ValueError
            if d['version']!=1 or d['phase'] not in ('ready','sending','sent'):
                raise ValueError
            if (args.learn!=d['learn'] or args.level!=d['level'] or
                    args.resume_key not in (None,d['key'])):
                raise SystemExit('断点学习模式或分组不一致，请核对启动参数；确认新局可用 --fresh')
            self.data=d
        except (ValueError,KeyError,TypeError,IndexError):
            raise SystemExit('断点损坏，停止；确认新局后可用 --fresh')
        return True

    def write(self,**fields):
        self.data.update(fields,updated=time.time())
        atomic(self.path,json.dumps(self.data,default=int).encode())

    def clear(self):
        atomic(self.path,b'{}')
        self.data={}
        self.frames.clear()
        self.before_tray=None
        self.seen=self.box=None

    def ready(self,st,pending,history,steps):
        bd,ps,box=st
        self.data={}
        self.box=box
        self.write(version=1,phase='ready',board=bd,pieces=cards(ps),batch=cards(pending),
                   learn=bool(history),level=history.level if history else None,
                   key=history.key if history else None,last=history.last if history else None,
                   latest=history.latest if history else None,memory=memory_id(history),steps=steps)

    def observe(self,frame,st):
        if st:
            self.box=st[2]
            self.seen=dict(board=st[0],pieces=cards(st[1]))
        if self.box:
            x,y,w,h=map(int,self.box)
            roi=frame[max(0,y):y+round(h*1.35),max(0,x):x+w]
            if roi.size:
                self.frames.append(cv2.resize(roi,(540,730)))

    def fault(self,reason):
        trace('fault',reason=reason,checkpoint=self.data,last_read=self.seen)
        folder=self.path.parent/'ice_diagnostics'
        try:
            folder.mkdir(exist_ok=True)
            expected=self.data.get('predicted',self.data.get('board'))
            diff=None
            if expected and self.seen:
                diff=[f'r{r+1}c{c+1}' for r in range(8) for c in range(8)
                      if expected[r][c]!=self.seen['board'][r][c]]
            for i,frame in enumerate(self.frames):
                ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,82])
                if ok:
                    atomic(folder/f'frame{i}.jpg',jpg.tobytes())
            tray=None
            if self.before_tray is not None:
                ok,png=cv2.imencode('.png',self.before_tray)
                if ok:
                    tray='before_tray.png'
                    atomic(folder/tray,png.tobytes())
            report=dict(time=time.time(),reason=reason,before_tray=tray,checkpoint=self.data,last_read=self.seen,
                        diff=diff,frames=len(self.frames))
            atomic(folder/'latest.json',json.dumps(report,ensure_ascii=False,default=int,indent=2).encode())
        except (OSError,cv2.error) as exc:
            print('诊断保存失败',exc,flush=True)

    def classify(self,st):
        d=self.data
        old=unpack_cards(d['pieces'])
        if st[0]==d['board'] and shapes(st[1])==shapes(old):
            return 'unchanged'
        # 兼容旧版将带宝石的四格折形裁成中央竖双格的未生效断点。
        if (d['phase']=='sent' and d['attempt']>=3 and st[0]==d['board'] and
                len(old)==len(st[1])==3 and d['batch']==d['pieces']):
            i=d['index']; q=st[1][i]
            if (old[i]['cells']==[(0,0),(0,1)] and q.get('anchored') and
                    q['cells']==[(0,0),(1,0),(1,1),(2,1)] and (2,1) in q['gems'] and
                    all(old[j]['cells']==st[1][j]['cells'] for j in range(3) if j!=i)):
                return 'corrected'
        if d['phase']=='ready':
            return None
        expected=d['predicted'],shapes(unpack_cards(d['left']))
        if matches(st,expected):
            return 'applied'
        piece=old[d['index']]
        # 旧版将完整六格裁成中央双格。仅接受预测完全命中、同槽余牌有独立锚点的情况。
        if (d['phase']=='sent' and d['attempt']==1 and len(old)==3 and len(st[1])==len(d['left'])==2
                and st[0]==expected[0] and st[0]!=d['board']):
            remaining=[(i,p) for i,p in enumerate(old) if i!=d['index']]
            changed=[(i,p,q) for (i,p),q in zip(remaining,st[1]) if set(p['cells'])!=set(q['cells'])]
            # 旧版右槽漏掉白冰端点。仅接受同槽、原盘预测完全匹配且另一牌未变的已落子断点。
            if len(changed)==1 and all(q.get('box') and abs(q['box'][0]+q['box'][2]/2-(121+241*i))<=11
                                       for (i,_),q in zip(remaining,st[1])):
                _,p,q=changed[0]
                if (q.get('anchored') and q['box'][2:]==(129,129) and q.get('recovery',{}).get('mode')=='white_tip'
                        and q.get('gems') in ([(0,0)],[(2,2)])
                        and set(p['cells'])=={(0,0),(1,1)} and set(q['cells'])=={(0,0),(1,1),(2,2)}):
                    return 'misread_applied'
            if len(changed)==1 and all(q.get('box') and abs(q['box'][0]+q['box'][2]/2-(121+241*i))<=6
                                       for (i,_),q in zip(remaining,st[1])):
                _,p,q=changed[0]
                if q.get('anchored') and not q.get('gems'):
                    for w,h in ((3,2),(2,3)):
                        if (set(p['cells'])=={(0,0),(h-2,w-2)} and
                                set(q['cells'])=={(x,y) for x in range(w) for y in range(h)}):
                            return 'misread_applied'
        # 旧版把较大的牌读小后实际仍落下了整张牌，且余牌中也有误读。
        # 只接受原盘无消线、旧预测新增被实际新增完全包含、实际新增为合法形状，
        # 且余牌至少有一块仍与旧记录一致的已落子断点；不推断新发手牌。
        if d['phase']=='sent' and d['attempt']==1 and expected[1] and len(st[1])==len(d['left']):
            before=bits(d['board']); pred=bits(expected[0]); actual=bits(st[0])
            absent=pred ^ before; present=actual ^ before
            if (before & pred==before and before & actual==before and actual!=pred
                    and absent and absent & ~present==0
                    and absent.bit_count()==len(piece['cells'])):
                pts=[(i%8,i//8) for i in range(64) if present>>i&1]
                c=min(x for x,_ in pts); r=min(y for _,y in pts)
                shape=sorted(((x-c,y-r) for x,y in pts),key=lambda t:(t[1],t[0]))
                w=max(x for x,_ in shape)+1; h=max(y for _,y in shape)+1
                actual_shapes=shapes(st[1]); left_shapes=expected[1]
                common=sum((actual_shapes & left_shapes).values())
                if (valid_shape(shape,w,h) and len(shape)>len(piece['cells']) and
                        shape!=piece['cells'] and actual_shapes!=left_shapes and
                        common>=max(1,len(d['left'])-1)):
                    return 'misread_applied'
        # 深蓝斜三格 + 一个虚假角：同一合法位置必须同时解释旧预测和消除后的实盘。
        # 旧版漏读斜双格的一端：仅当原预测命中一个新增格、另一格与其对角相邻，
        # 原盘无损、余牌相符且复算无消除时，才确认已经落子。
        if (d['phase']=='sent' and piece['cells']==[(0,0)] and expected[1]
                and shapes(st[1])==expected[1] and len(st[1])==len(old)-1):
            before=bits(d['board']); predicted=bits(expected[0]); observed=bits(st[0])
            if (before & predicted==before and predicted & observed==predicted
                    and (predicted ^ before).bit_count()==1 and (observed ^ before).bit_count()==2):
                i=(predicted ^ before).bit_length()-1; j=(observed ^ predicted).bit_length()-1
                x,y=i%8,i//8; a,b=j%8,j//8
                if abs(x-a)==abs(y-b)==1:
                    c,r=min(x,a),min(y,b)
                    if plan.apply(d['board'],[(x-c,y-r),(a-c,b-r)],c,r)==(st[0],0):
                        return 'diagonal2'
        # 旧版可能把斜双格读成小 L，甚至误算消线。只认同一位置，实盘仅两格新增且无消除。
        if (len(piece['cells'])==3 and piece['w']==piece['h']==2 and expected[1]
                and shapes(st[1])==expected[1] and len(st[1])==len(old)-1
                and st[0]!=d['board']):
            diag=[cell for cell in piece['cells'] if (1-cell[0],1-cell[1]) in piece['cells']]
            hits=[(c,r) for c,r in plan.all_moves(d['board'],piece)
                  if len(diag)==2 and plan.apply(d['board'],piece['cells'],c,r)[0]==expected[0]
                  and plan.apply(d['board'],diag,c,r)==(st[0],0)]
            if len(hits)==1:
                return 'diagonal2'
        if len(piece['cells'])==4 and expected[1] and shapes(st[1])==expected[1]:
            corners={(0,0),(2,0),(0,2),(2,2)}
            for diag in ([(0,0),(1,1),(2,2)],[(2,0),(1,1),(0,2)]):
                extra=set(piece['cells'])-set(diag)
                if len(extra)!=1 or not extra<=corners:
                    continue
                hits=[]
                for c,r in plan.all_moves(d['board'],piece):
                    predicted,n=plan.apply(d['board'],piece['cells'],c,r)
                    if predicted!=expected[0]:
                        continue
                    actual,k=plan.apply(d['board'],diag,c,r)
                    if actual==st[0] and k==n:
                        hits.append((c,r))
                if len(hits)==1:
                    return 'diagonal3'
        # 无消除、剩余手牌完全匹配：只接受原2x2范围内缺一角的小L。
        # 不允许用任意单格差异放行，也不从新一批随机手牌推断。
        square={(0,0),(1,0),(0,1),(1,1)}
        if (len(old)==1 and not expected[1] and len(st[1])==3 and set(piece['cells'])==square
                and st[0]!=d['board'] and bits(st[0]) & bits(d['board'])==bits(d['board'])
                and (bits(st[0])^bits(d['board'])).bit_count()==3):
            # 换手后，完整方块预测消线而实际三格未消：四种缺角中必须唯一命中。
            hits=[]
            for c,r in plan.all_moves(d['board'],piece):
                predicted,n=plan.apply(d['board'],piece['cells'],c,r)
                if predicted!=expected[0]:
                    continue
                for corner in square:
                    if plan.apply(d['board'],list(square-{corner}),c,r)==(st[0],0):
                        hits.append((c,r,corner))
            if len(hits)==1:
                return 'square_to_L'
        if (expected[1] and shapes(st[1])==expected[1] and
                set(old[d['index']]['cells'])==square):
            before=bits(d['board']); predicted=bits(expected[0]); actual=bits(st[0])
            added=predicted ^ before
            if (before & ~actual==0 and actual & ~predicted==0 and
                    added.bit_count()==4 and (actual ^ before).bit_count()==3):
                c=min(i%8 for i in range(64) if added>>i&1)
                r=min(i//8 for i in range(64) if added>>i&1)
                if c<7 and r<7 and added==0x303<<(8*r+c):
                    cells=[(x,y) for x,y in square if actual>>(8*(r+y)+c+x)&1]
                    board,lines=plan.apply(d['board'],cells,c,r)
                    if not lines and board==st[0]:
                        return 'square_to_L'
        # 旧断点：最后一块大 L 的对角雪地被误算成孤立格。
        # 必须恰好换成三张新牌，完整重算旧预测和实际结果，不能忽略任意单格差异。
        if len(old)==1 and not d['left'] and len(st[1])==3 and st[0]!=d['board']:
            piece=old[0]
            for x,y in ((0,0),(0,2),(2,0),(2,2)):
                elbow={(x,i) for i in range(3)}|{(i,y) for i in range(3)}
                if set(piece['cells'])!=elbow|{(2-x,2-y)}:
                    continue
                for c,r in plan.all_moves(d['board'],piece):
                    if (plan.apply(d['board'],piece['cells'],c,r)==(expected[0],0) and
                            plan.apply(d['board'],list(elbow),c,r)==(st[0],0)):
                        return 'large_L'
        # 只使用当前窗口坐标；不回放旧抓取点。
        if actual_move((d['board'],old,st[2]),old[d['index']],st,expected) is not None:
            return 'offset'

    def restore(self,st,history):
        d=self.data
        kind=self.classify(st)
        if not kind:
            self.fault('断点与当前盘面或手牌不符')
            raise SystemExit('断点不匹配，未操作。确认已换新局才使用 --fresh')
        batch=unpack_cards(d['batch']) or None
        if kind in ('square_to_L','large_L','diagonal3','diagonal2','misread_applied'):
            batch=None  # 不把误识别的方块计入频率
        moved=kind in ('applied','offset','square_to_L','large_L','diagonal3','diagonal2','misread_applied')
        if history:
            history.key=d['key']
            history.refresh()
            print(f'恢复原实盘分组 {history.key:016x}',flush=True)
            history.last,history.latest=d['last'],d['latest']
            if moved:
                completed=batch if not d['left'] else None
                if memory_id(history)==d['memory']:
                    history.verified(st[0],completed)
                else:
                    # 经验原子替换成功但 ready 尚未落盘：宁可漏记也不重复写。
                    history.latest=bits(st[0])
                    if completed:
                        history.last=history.latest
                    print('经验文件已更新，本步不重复写入')
        print('断点已核对',kind,'剩余手牌',len(st[1]),flush=True)
        return (st[1] if len(st[1])==3 else batch),d['steps']+int(moved)


def first_hand(desktop,initial):
    # 新关发牌可能分帧出现，必须三个不同槽位连续三帧相同。
    prev=None
    streak=0
    for i in range(24):
        if i==0:
            st=initial
        else:
            time.sleep(.25)
            frame=desktop.capture()
            st=None if reward_colors(frame) else recognize(frame,vision=getattr(desktop,'vision',None))
            desktop.cp.observe(frame,st)
        if st and len(st[1])==3:
            centers=sorted(p['box'][0]+p['box'][2]/2 for p in st[1])
            if all(abs(a-b)<=20 for a,b in zip(centers,(121,362,603))):
                streak=streak+1 if same_view(prev,st) else 1
                if streak>=max(3,repair_frames(st)):
                    return st
                prev=st
                continue
        prev=None
        streak=0
    desktop.cp.fault('首手未确认三个独立槽位，未落子')
    raise SystemExit('首手未完整识别，已保留诊断截图，未落子')


def repair_frames(st):
    scores=[p['recovery']['score'] for p in st[1] if p.get('recovery')]
    if not scores:return 2
    return 3 if min(scores)>=98 else 4 if min(scores)>=95 else 5


def stable(desktop,expected=None):
    prev=None
    streak=0
    causes=Counter()
    for _ in range(22 if expected else 10):
        why=[]
        frame=desktop.capture()
        desktop.reward_pending=reward_colors(frame)
        if desktop.reward_pending:
            return None
        st=recognize(frame,why,expected,getattr(desktop,'vision',None))
        if getattr(desktop,'cp',None):
            desktop.cp.observe(frame,st)
        if trace_sink:
            diff=[f'r{r+1}c{c+1}' for r in range(8) for c in range(8) if st[0][r][c]!=expected[0][r][c]] if st and expected else None
            trace('frame',attempt=_+1,expected=expected[0] if expected else None,left=list(expected[1].elements()) if expected else None,diff=diff,why=why,matched=bool(st and (not expected or matches(st,expected))),stable=same_view(st,prev))
        if st and (expected is None or matches(st,expected)):
            streak=streak+1 if same_view(st,prev) else 1
            if streak>=repair_frames(st):
                return st
            prev=st
            causes['等待连续多帧一致']+=1
        else:
            if st and st[0]!=expected[0]:
                diff=[f'r{r+1}c{c+1}' for r in range(8) for c in range(8) if st[0][r][c]!=expected[0][r][c]]
                reason='盘面差异 '+','.join(diff[:8])
            elif st:
                reason=f'预期 {expected[1] or "新发3块"} 实际 {shapes(st[1])}'
            else:
                reason=why[0] if why else '识别失败'
            causes[reason]+=1
            prev=None
        time.sleep(.22)
    if getattr(desktop,'cp',None):
        desktop.cp.fault(causes.most_common(3))
    print('读盘超时：',causes.most_common(2),flush=True)
    return None


class GripBook:
    # 形状位图、抓取格、微调编号、成功标志，不存绝对屏幕坐标。
    limit=GRIP_LIMIT
    shifts=((0,0),(.10,-.04),(-.10,.04),(0,-.12),(0,.12))

    def __init__(self,path):
        import struct
        self.path=path
        self.fmt=struct.Struct('<IBBB')
        self.rows=[]
        if path.exists():
            if path.stat().st_size>self.limit*self.fmt.size or path.stat().st_size%self.fmt.size:
                raise SystemExit('抓取记录长度异常，未覆盖')
            self.rows=list(self.fmt.iter_unpack(path.read_bytes()))
            for mask,cell,j,ok in self.rows:
                if not (0<mask<1<<25 and mask&(1<<cell) and j<len(self.shifts) and ok<=1):
                    raise SystemExit('抓取记录异常，未覆盖')

    def remember(self,key,success):
        rows=(self.rows+[(*key,int(success))])[-self.limit:]
        tmp=self.path.with_suffix('.bin.tmp')
        tmp.write_bytes(b''.join(self.fmt.pack(*row) for row in rows))
        tmp.replace(self.path)
        self.rows=rows

    def candidates(self,p,box,dst,limit):
        mask=sum(1<<(5*y+x) for x,y in p['cells'])
        stats={}
        for shape,cell,j,ok in self.rows:
            if shape==mask:
                pair=stats.setdefault((cell,j),[0,0])
                pair[0]+=ok
                pair[1]+=1
        # 平滑成功率；无历史时优先靠近中心的实体格和零偏移。
        pool=[]
        for (x,y),pt in p['points'].items():
            cell=5*y+x
            dist=(2*x+1-p['w'])**2+(2*y+1-p['h'])**2
            for j,(dx,dy) in enumerate(self.shifts):
                won,total=stats.get((cell,j),(0,0))
                pool.append((-(won+1)/(total+2),dist,j,cell,pt,dx,dy))
        used=set()
        last=None
        for _ in range(limit):
            if len(used)==len(p['cells']):
                used.clear()
            opts=[v for v in pool if v[3] not in used and (last is None or v[2]!=last[0])
                  and (len(p['cells'])==1 or last is None or v[3]!=last[1])]
            if not opts:
                break
            item=min(opts)
            pool.remove(item)
            _,_,j,cell,pt,dx,dy=item
            used.add(cell)
            last=j,cell
            # 单格无第二个实体格，在格内移动约4像素。终点微调不超过0.12格。
            if len(p['cells'])==1:
                pt=(round(pt[0]+dx*box[2]*.06),round(pt[1]+dy*box[3]*.06))
            end=(round(dst[0]+dx*box[2]*.12),round(dst[1]+dy*box[3]*.12))
            yield (mask,cell,j),pt,end


def actual_move(before,p,observed,expected):
    # 不凭差异格数猜测。逐一应用合法落点（含同步消行列），比较全部64格。
    if not observed or observed[0]==before[0] or observed[0]==expected[0]:
        return None
    if max(abs(a-b) for a,b in zip(before[2],observed[2]))>3:
        return None
    left=expected[1]
    if left:
        if shapes(observed[1])!=left:
            return None
    elif len(observed[1])!=3:
        return None
    hits=[]
    for c,r in plan.all_moves(before[0],p):
        board,lines=plan.apply(before[0],p['cells'],c,r)
        if board==observed[0]:
            hits.append((c,r,lines))
    return hits[0] if len(hits)==1 else None


def resume_read(desktop,cp,args):
    conflicts=[]
    st=confirmed_read(desktop,cp,conflicts)
    if st or len(conflicts)!=3 or not all(same_view(conflicts[0],s) for s in conflicts):
        return st,True
    current=conflicts[0]
    confirm=getattr(args,'confirm_board',None)
    if len(current[1])!=3 or current[0]==cp.data['board'] or not confirm:
        raise SystemExit('旧断点与稳定盘面不符，已保留断点并停止')
    saved=cp.path.read_bytes()
    if json.loads(saved)!=cp.data or not confirm():
        raise SystemExit('未切换盘面，已保留旧断点')
    deadline=time.monotonic()+15
    while desktop.u.GetForegroundWindow()!=desktop.hwnd:
        if args.cancel.is_set() or time.monotonic()>=deadline:
            raise SystemExit('已取消或未切回游戏，保留旧断点')
        time.sleep(.1)
    desktop.guard()
    if getattr(desktop,'vision',None):desktop.vision.select(None)
    check=stable(desktop)
    if not same_view(current,check) or getattr(desktop,'reward_pending',False) or cp.path.read_bytes()!=saved:
        raise SystemExit('确认后盘面或断点已变化，已停止')
    desktop.guard()
    backup=cp.path.with_name('checkpoint-'+str(time.time_ns())+'.bak')
    with backup.open('xb') as out:out.write(saved)
    if backup.read_bytes()!=saved:raise SystemExit('旧断点备份校验失败')
    trace('checkpoint_rebase',backup=str(backup),actual=snapshot(check))
    print('旧断点已备份：',backup,flush=True)
    cp.data={}
    args.resume_key=None
    return check,False


def confirmed_read(desktop,cp,conflicts=None):
    # 两组独立双帧；排除刷新动画和单次误识别。最多三轮，不发送鼠标事件。
    for _ in range(3):
        time.sleep(.45)
        a=stable(desktop)
        if getattr(desktop,'reward_pending',False):
            return None
        if a and (not cp.data or cp.classify(a)):
            time.sleep(.4)
            b=stable(desktop)
            if same_view(a,b):
                return b
        elif a and conflicts is not None:
            conflicts.append(a)
    cp.fault('稳定盘面与旧断点不匹配' if conflicts and len(conflicts)==3 and all(same_view(conflicts[0],s) for s in conflicts) else '多轮复核未能确认棋盘及手牌')
    return None


def unchanged_tray(a,b):
    # 仅用于独立稳定读盘后的重试判定，不放宽逐帧稳定性要求。
    if not a or not b or a[0]!=b[0] or len(a[1])!=len(b[1]):
        return False
    if max(abs(x-y) for x,y in zip(a[2],b[2]))>3:
        return False
    def slot(p):
        bx,by,bw,bh=p['box']
        return min(range(3),key=lambda i:abs(bx+bw/2-(121+241*i)))
    for p,q in zip(a[1],b[1]):
        if (set(p['cells'])!=set(q['cells']) or slot(p)!=slot(q) or
                set(p.get('gems',[]))!=set(q.get('gems',[])) or
                max(abs(x-y) for x,y in zip(p['src'],q['src']))>a[2][2]*.018):
            return False
    return True


def clipped_top_only(fresh,planned):
    # 仅在第二轮独立复核后，允许原近方形棋盘的上沿向内收缩。
    if not fresh or not planned or not planned[1]:
        return False
    x,y,w,h=planned[2]
    xx,yy,ww,hh=fresh[2]
    if not (abs(w-h)<=w*.012 and 3<yy-y<=w*.04 and hh<h and
            max(abs(xx-x),abs(xx+ww-x-w),abs(yy+hh-y-h))<=2):
        return False
    if not unchanged_tray((fresh[0],fresh[1],planned[2]),planned):
        return False
    return all(max(abs(i-j) for i,j in zip(p['src'],q['src']))<=3
               for p,q in zip(fresh[1],planned[1]))


def grip_inside(box,p,cell,src):
    # 从实际抓点反投影到托盘；不信任缓存的 points，也不接受 L 形空格。
    x,y,w,h=box
    bx,by,bw,bh=p['box']
    if cell not in p['cells'] or min(w,h,bw,bh)<=0:
        return False
    u=((src[0]-x)*723/w-bx)*p['w']/bw
    v=((src[1]-y)*725/h-by)*p['h']/bh
    return (y+h<src[1] and x<=src[0]<x+w and
            abs(u-cell[0]-.5)<=.35 and abs(v-cell[1]-.5)<=.35)


def recovery_feedback(vision,before,p,after,expected):
    # 只评估被实际拖动的牌。消行、偏移、抓空和未决结果不能当作形状标签。
    info=p.get('recovery')
    if not info or vision.key is None or not after:return
    old,new=bits(before[0]),bits(after[0])
    if old & ~new or old==new:return
    added=[(i%8,i//8) for i in range(64) if ((new^old)>>i)&1]
    x0=min(x for x,y in added);y0=min(y for x,y in added)
    truth={(x-x0,y-y0) for x,y in added}
    if not valid_shape(truth,max(x for x,y in truth)+1,max(y for x,y in truth)+1):return
    if expected[1]:
        remaining=[q for q in before[1] if q is not p]
        if len(remaining)!=len(after[1]) or shapes(after[1])!=expected[1]:return
        for q,r in zip(remaining,after[1]):
            if set(q['cells'])!=set(r['cells']) or set(q.get('gems',()))!=set(r.get('gems',())):return
            if abs(q['box'][0]-r['box'][0])>12:return
    elif len(after[1])!=3:return
    ok=truth==set(p['cells'])
    if ok!=matches(after,expected):return
    if not ok and any(set(q['cells'])==truth for q in before[1] if q is not p):return
    event=recovery.code((old,new,info['pattern']))
    try:
        if vision.recovery.record(vision.key,info['pattern'],event,ok):
            trace('recovery_feedback',repair=info,accepted=ok,actual=sorted(truth))
            print('纠错学习：',info['mode'],'已验证' if ok else '形状不符，已降权',flush=True)
    except OSError as exc:
        print('纠错经验保存失败，保留原文件',exc,flush=True)


def try_drag(desktop,st,p,dst,expected,book,limit):
    index=next(i for i,q in enumerate(st[1]) if q is p)
    original=p
    for attempt,(key,src,end) in enumerate(book.candidates(original,st[2],dst,limit),1):
        fresh=stable(desktop,(st[0],shapes(st[1])))
        if not unchanged_tray(fresh,st):
            initial=fresh
            fresh=confirmed_read(desktop,desktop.cp)
            if (same_view(initial,fresh) and clipped_top_only(initial,st)
                    and clipped_top_only(fresh,st)):
                trace('board_top_rechecked',planned=st[2],observed=fresh[2])
                print('多帧复核仅棋盘上沿内缩，保留原落点，使用最新抓点',flush=True)
            elif not unchanged_tray(fresh,st):
                desktop.cp.fault('操作前画面变化')
                raise SystemExit('操作前画面变化，取消拖动')
        cell=(key[1]%5,key[1]//5)
        p=fresh[1][index]
        if p.get('recovery') or original.get('recovery'):
            if (not p.get('recovery') or not original.get('recovery') or
                    any(p['recovery'][k]!=original['recovery'][k] for k in ('pattern','grid'))):
                cp_reason='操作前纠错证据发生变化'
                desktop.cp.fault(cp_reason)
                raise SystemExit(cp_reason)
            print('自适应纠错复核通过：',p['recovery']['mode'],'证据分',p['recovery']['score'],flush=True)
        src=tuple(v+new-old for v,new,old in zip(src,p['points'][cell],original['points'][cell]))
        if not grip_inside(fresh[2],p,cell,src):
            trace('invalid_grip',src=src,cell=cell,source=snapshot(fresh))
            desktop.cp.fault('抓点偏离手牌实体格')
            raise SystemExit('抓点偏离手牌实体格，已取消拖动')
        print(f'抓取 {attempt}/{limit}: {src} -> {end}',flush=True)
        cp=desktop.cp
        if cp.frames:
            cp.before_tray=cp.frames[-1][535:].copy()
        cp.write(phase='sending',index=index,
                 src=src,end=end,predicted=expected[0],left=list(expected[1].elements()),attempt=attempt)
        trace('drag',checkpoint=cp.data,grip=key,source=snapshot(fresh))
        desktop.send(src,end)
        cp.write(phase='sent')
        trace('released',attempt=attempt)
        if not expected[1] and getattr(desktop,'vision',None):
            desktop.vision.cache=None  # 新一批首次识别前启用此前累计样本
        # 给动画和网络延迟留时间；始终只接受完整预测结果。
        verified=stable(desktop,expected)
        if getattr(desktop,'reward_pending',False):
            print('检测到奖励页，转入通关确认，不重拖',flush=True)
            return None
        if verified:
            book.remember(key,True)
            return verified
        check=confirmed_read(desktop,cp)
        if not check:
            # 回弹或延迟时再做一轮有限复核，仍走同一套结果校验。
            check=confirmed_read(desktop,cp)
        if check and matches(check,expected):
            book.remember(key,True)
            return check
        if check and cp.classify(check) in ('square_to_L','large_L','diagonal3','diagonal2','misread_applied'):
            print('已按实际形状核对盘面与手牌变化，不重拖，跳过本批形状学习',flush=True)
            return check
        actual=actual_move(st,p,check,expected)
        if actual is not None:
            confirm=stable(desktop)
            if same_view(check,confirm):
                c,r,lines=actual
                book.remember(key,False)
                print(f'确认落点偏移：实际第{r+1}行第{c+1}列，消{lines}线；不重拖，按实盘重新规划',flush=True)
                return confirm
        if not unchanged_tray(check,st):
            cp.fault('未确认原盘及同槽手牌，禁止重拖')
            return None
        print('复核：64格、手牌形状与槽位未变，抓取中心',st[1][index]['src'],'->',check[1][index]['src'],flush=True)
        book.remember(key,False)
        print('未生效：盘面及手牌仍与拖动前一致',flush=True)
    desktop.cp.fault('达到单块拖动上限，盘面未变化')
    raise SystemExit('达到单块拖动上限，停止；不记为游戏失败')


def run(args):
    from pathlib import Path
    data_dir=getattr(args,'data_dir',Path(__file__).parent)
    # 手动关卡编号和自动棋盘指纹使用不同文件，避免分组冲突。
    filename='ice_levels.bin' if args.level is not None else 'ice_live.bin'
    history=LiveMemory(data_dir.joinpath(filename),args.level) if args.learn else None
    pending=None
    ocr=None
    if args.play:
        try:
            from rapidocr_onnxruntime import RapidOCR
            ocr=RapidOCR()
        except ImportError:
            if args.retries or history:
                raise SystemExit('实盘学习和自动重开需要 python -m pip install rapidocr-onnxruntime')
            print('未安装 OCR，遇到结算页只停止，不点击。')
    book=GripBook(data_dir.joinpath('ice_grips.bin')) if args.play else None
    cp=Checkpoint(data_dir.joinpath('ice_checkpoint.json')) if args.play else None
    resuming=bool(cp and cp.load(args))
    total=0
    cancel=getattr(args,'cancel',None)
    if cancel and cancel.is_set():
        return
    desktop=None if args.image else Desktop()
    if desktop:
        desktop.cancel=cancel
        if desktop.mode=='wechat':
            if args.play:
                desktop.ensure_fullscreen()
            if getattr(args,'on_window',None):
                x,y,w,h=desktop.box
                if desktop.windows.fullscreen(desktop.hwnd,desktop.box):
                    # 日志留在全屏两侧，避开居中的竖屏游戏。
                    margin=max(0,int((w-h*.65)/2))
                    x,w=x+margin,w-2*margin
                args.on_window((x,y,w,h))
    vision=None
    if cp:
        desktop.cp=cp
        if history and not args.no_vision:
            name='ice_vision_levels.bin' if args.level is not None else 'ice_vision.bin'
            vision=desktop.vision=VisualMemory(data_dir.joinpath(name))
            vision.recovery=recovery.RecoveryBook(data_dir/'ice_recovery.bin')
            print('自适应纠错已启用，已有实盘反馈',len(vision.recovery.rows),flush=True)
            vision.select(cp.data['key'] if resuming else args.level if args.level is not None else args.resume_key)
            print('视觉学习已启用，已有样本',len(vision.rows),flush=True)
    if desktop and args.stop_at:
        desktop.stop_at=args.stop_at
        desktop.guard()
    verified=None
    expected=None
    count=retries=0
    can_start=bool(args.play and ocr)
    advancing=False
    while True:
        if args.image:
            im=cv2.imdecode(np.fromfile(args.image,dtype=np.uint8),1)
            if im is None:
                raise SystemExit('无法解码图片')
            st=recognize(im)
        else:
            if resuming:
                if cp.data['phase']!='ready':
                    time.sleep(1.5)
                st,resuming=resume_read(desktop,cp,args)
            else:
                st=verified if verified is not None else stable(desktop,expected)
                if not st and cp and not expected:
                    st=confirmed_read(desktop,cp)
            verified=None
        if not st:
            if desktop and ocr:
                label,pt=result(desktop,ocr,can_start,history,resuming=resuming)
                if resuming and label=='开始挑战':
                    print('双帧确认已返回开始页，清除旧断点，开始新挑战',flush=True)
                if label:
                    cp.clear()
                    if vision:
                        vision.select(None)
                    resuming=False
                    total=0
                    args.resume_key=None
                if label=='下一关':
                    if advancing or count>=args.steps or args.stop_on_win:
                        print('已通关，按设置或防重复点击停止')
                        return
                    print('已确认奖励页，点击下一关，清除上一关预测',flush=True)
                    desktop.send(pt)
                    advancing=True
                    can_start=True
                    expected=pending=verified=None
                    args.resume_key=None
                    if args.level is not None:
                        args.level+=1
                        history.level=args.level
                    # 等待过渡动画，不在同一奖励页重复点击。
                    for _ in range(16):
                        time.sleep(.35)
                        if not reward_colors(desktop.capture()):
                            break
                    time.sleep(.8)
                    continue
                if label and (can_start or retries<args.retries) and count<args.steps:
                    if label!='开始挑战':
                        if can_start:
                            raise SystemExit('退出后状态异常')
                        retries+=1
                    print('结算操作',label,'重开次数',retries,flush=True)
                    desktop.send(pt)
                    can_start=label=='退出'
                    expected=None
                    time.sleep(1)
                    continue
            raise SystemExit('画面不稳定、结算或落子结果不符，已停止，不再点击。')
        if cp and not resuming and not expected and (advancing or not args.partial):
            st=first_hand(desktop,st)
        bd,ps,box=st
        if advancing:
            print(f'下一关棋盘已确认：{sum(map(sum,bd))}格已占用，3块手牌',flush=True)
            advancing=False
        can_start=False
        restored=resuming
        if resuming:
            pending,total=cp.restore(st,history)
            resuming=False
            args.resume_key=None
        elif history and not expected:
            if args.resume_key is not None:
                if not any(row[0]==args.resume_key for row in history.records):
                    raise SystemExit('未找到原始分组')
                history.level=args.resume_key
                args.resume_key=None
                history.begin(bd)
                history.level=args.level
            else:
                history.begin(bd)
        if expected:
            if cp and cp.classify(st) in ('square_to_L','large_L','diagonal3','diagonal2','misread_applied'):
                pending=None
            if history:
                history.verified(bd,pending if not expected[1] else None)
            if not expected[1]:
                pending=None
            print('已验证第',count,'步：','盘面及手牌一致' if matches(st,expected) else '已按实际落点恢复',flush=True)
            total+=1
        elif len(ps)!=3 and args.play and not (args.partial or restored):
            raise SystemExit('起步手牌不是3块；确认是残局可加 --partial')
        plan.show(bd)
        print('手牌', [p['cells'] for p in ps],flush=True)
        if len(ps)==3:
            pending=ps
        elif not expected and not restored:
            pending=None
        if vision:
            vision.select(history.key)
            for j,q in enumerate(ps,1):
                if 'recovery' in q:
                    print(recovery.message(j,q['recovery']),flush=True)
                if 'visual_edit' in q:
                    print('视觉复核修正：第',j,'块，格',q['visual_edit'],flush=True)
        if cp:
            cp.ready(st,pending,history,total)
        if count>=args.steps:
            return
        mv=choose(bd,ps,history)
        if trace_sink:
            trace('plan',level=f'{history.key:016x}' if history else None,step=total+1,state=snapshot(st),move=mv,legal=[len(plan.all_moves(bd,q)) for q in ps],records=[row for row in history.records if row[0]==history.key] if history else [])
        if not mv:
            print('没有合法落点，等待失败界面')
            if args.play and ocr:
                time.sleep(1)
                label,pt=result(desktop,ocr,False,history)
                if label:
                    cp.clear()
                    if vision:
                        vision.select(None)
                    total=0
                if label=='下一关':
                    expected=None
                    pending=None
                    continue
                if label and retries<args.retries:
                    desktop.send(pt)
                    retries+=1
                    can_start=label=='退出'
                    expected=None
                    continue
            return
        i,c,r,lines=mv
        p=ps[i]
        dst=target(box,p,c,r)
        print(f'第{i+1}块 -> 第{r+1}行第{c+1}列，预计消{lines}线，{p["src"]} -> {dst}',flush=True)
        if not args.play:
            return
        after,_=plan.apply(bd,p['cells'],c,r)
        expected=after,shapes(ps[:i]+ps[i+1:])
        verified=try_drag(desktop,st,p,dst,expected,book,args.drag_retries+1)
        trace('outcome',checkpoint=cp.data,observed=snapshot(verified),classification=cp.classify(verified) if verified else 'unconfirmed')
        if vision and verified:
            recovery_feedback(vision,st,p,verified,expected)
            vision.record(st,p,verified,expected)
        count+=1


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--image',help='离线截图，不操作桌面')
    mode.add_argument('--play',action='store_true',help='允许实际拖动')
    cli.add_argument('--steps',type=int,default=1,help='落子步数上限，不含同一块的重拖，默认1')
    cli.add_argument('--drag-retries',type=int,choices=range(5),default=2,help='每块未生效时额外重拖次数，默认2')
    cli.add_argument('--retries',type=int,default=0,help='失败重开上限，默认0')
    cli.add_argument('--partial',action='store_true',help='允许从不足3块的残局开始')
    cli.add_argument('--learn',action='store_true',help='按关卡学习网页实盘失败和手牌，离线图片只读')
    cli.add_argument('--level',type=int,help='指定关卡编号；否则以启动时的棋盘为分组')
    cli.add_argument('--stop-at',help='北京时间截止日期和时间，例如 2026-12-16T03:55')
    cli.add_argument('--resume-key',type=lambda s:int(s,16),help='续接当前关卡的初始棋盘指纹')
    cli.add_argument('--stop-on-win',action='store_true',help='通关停留在奖励页，默认进入下一关')
    cli.add_argument('--fresh',action='store_true',help='确认新局时忽略旧断点，不删除学习经验')
    cli.add_argument('--no-vision',action='store_true',help='关闭视觉样本读写与纠偏，保留形状校验和策略学习')
    opts=cli.parse_args()
    if opts.resume_key is not None and (not opts.learn or opts.level is not None or not 0<=opts.resume_key<2**64):
        cli.error('续接需要 --learn 且不能同时指定关卡编号')
    if opts.stop_at:
        import datetime as dt, threading, os
        bj=dt.timezone(dt.timedelta(hours=8))
        opts.stop_at=dt.datetime.strptime(opts.stop_at,'%Y-%m-%dT%H:%M').replace(tzinfo=bj).timestamp()
        if opts.stop_at-time.time()<10:
            cli.error('已过截止时间或剩余时间不足')
        def watchdog():
            while time.time()<opts.stop_at-1:
                time.sleep(min(.2,max(0,opts.stop_at-1-time.time())))
            os._exit(0)
        threading.Thread(target=watchdog,daemon=True).start()
    if opts.level is not None and (not opts.learn or not 0<opts.level<2**64):
        cli.error('--level 需要 --learn 和正整数编号')
    if opts.partial and opts.learn and opts.level is None and opts.resume_key is None:
        cli.error('残局学习请用 --level 指定关卡')
    if opts.steps<1 or opts.retries<0 or (opts.retries and not opts.play):
        cli.error('检查步数、重开上限及 --play 参数')
    run(opts)
