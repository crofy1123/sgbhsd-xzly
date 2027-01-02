"""只从实盘反馈更新；历史记录不能替代当帧的视觉证据。"""
import hashlib
import struct
from collections import Counter

LIMIT=16384
ROW=struct.Struct('<QQQb')  # 关卡、错误模式、局面动作、正负反馈


def code(value):
    return int.from_bytes(hashlib.blake2b(repr(value).encode(),digest_size=8).digest(),'little')


MODE_LABELS={
    'bottom_white':'按底边补全白冰竖三格',
    'white_tip':'按端点宝石补全白冰斜三格',
    'blue_snow':'复核蓝冰斜三格雪纹空角',
    'glint':'复核斜双宝石空角亮斑',
    'snow':'排除孤立雪格',
    'missing':'找回缺失轮廓',
    'clipped':'补全残缺轮廓',
}


def message(index,info):
    # 显示名称缺失时保留原模式名，不中断已通过复核的读盘流程。
    mode=info.get('mode') or '未命名'
    label=MODE_LABELS.get(mode,mode)
    return f"自适应纠错：第 {index} 块 {label} 证据分 {info.get('score','未知')}"


class RecoveryBook:
    def __init__(self,path):
        self.path=path
        data=path.read_bytes() if path.exists() else b''
        if len(data)>LIMIT*ROW.size or len(data)%ROW.size:
            raise SystemExit('纠错经验文件长度异常，已保留原文件')
        self.rows=list(ROW.iter_unpack(data))
        if any(r[-1] not in (-1,1) for r in self.rows):
            raise SystemExit('纠错经验标签异常，已保留原文件')
        self.reindex()

    def reindex(self):
        self.seen=set();self.votes=Counter()
        for level,pattern,event,label in self.rows:
            if (level,event) in self.seen:continue
            self.seen.add((level,event))
            self.votes[level,pattern,label]+=1

    def score(self,level,pattern):
        good=self.votes[level,pattern,1];bad=self.votes[level,pattern,-1]
        if bad>=2 and bad*3>=good:return 0
        return min(100,96+min(4,good)-4*bad)

    def record(self,level,pattern,event,ok):
        if level is None or (level,event) in self.seen:return False
        rows=(self.rows+[(level,pattern,event,1 if ok else -1)])[-LIMIT:]
        tmp=self.path.with_suffix('.bin.tmp')
        tmp.write_bytes(b''.join(ROW.pack(*row) for row in rows))
        tmp.replace(self.path)
        self.rows=rows;self.reindex()
        return True


def isolated_snow(raw,w,h,kind,shape):
    hit=shape(raw,w,h)
    if not hit:return None
    cells,gems=hit
    extra=[(k%w,k//w) for k,f in enumerate(raw) if kind(f)=='.' and f[0]>175 and 9.2<=f[1]<30]
    if len(extra)==1 and all(max(abs(i-extra[0][0]),abs(j-extra[0][1]))>1 for i,j in cells):
        return hit


def diagonal_glint(box,sx,ty,anchors,sample,kind,edge_clear,book=None,level=None):
    # 灰度候选冲突前复核两个独立宝石；只有一个弱雪斑可例外，不能吞掉真冰。
    if not box or len(anchors)!=2:return None
    bx,by,bw,bh=box
    if not (82<=bw<=91 and 82<=bh<=91):return None
    (ax,ay),(cx,cy)=sorted(anchors,key=lambda p:p[1])
    if abs(abs(ax-cx)-43)>4 or abs(cy-ay-43)>4:return None
    x=round((ax+cx-43)/2);y=round((ay+cy-43)/2)
    if abs(x+21-sx)>10 or abs(y+21-ty)>12 or abs(x-bx-21)>6 or abs(y-by-21)>6:return None
    side=int(ax>cx);cells=[(side,0),(1-side,1)]
    empty=[(1-side,0),(side,1)]
    weak=set()
    for d in (0,2,-2):
        def at(u,v):return sample(x+43*u+d,y+43*v-d)
        if any(kind(at(*pt))!='G' for pt in cells):return None
        for u,v in empty:
            f=at(u,v)
            if not f or not edge_clear(x+43*u+d,y+43*v-d):return None
            if kind(f)=='.':continue
            m,dev,s,g,e=f
            if not (kind(f)=='?' and 150<=m<=190 and dev<=19 and s<=70 and g<=2 and e<=6):return None
            weak.add((u,v))
        if any(kind(at(i,j))!='.' for i in (-1,0,1,2) for j in (-1,0,1,2)
               if i not in (0,1) or j not in (0,1)):return None
    if len(weak)!=1:return None
    pattern=code(('glint',tuple(cells)))
    score=book.score(level,pattern) if book and level is not None else 96
    if score<90:raise ValueError('历史实盘反例，暂停斜牌纠错')
    return box,cells,cells.copy(),dict(mode='glint',pattern=pattern,score=score,grid=tuple(cells))


def blue_snow(box,sx,ty,anchors,sample,kind,book=None,level=None,audit=None):
    # 实测整框、端点宝石和槽位分别定位，避免把雪纹当成第四块冰。
    if not box or len(anchors)!=1:return None
    bx,by,bw,bh=box
    ax,ay=map(round,anchors[0]);dx=1 if ax>sx else -1;dy=1 if ay>ty else -1
    x,y=ax-43*dx,ay-43*dy
    if not (124<=bw<=134 and 124<=bh<=134 and abs(x-sx)<=10 and abs(y-ty)<=9
            and abs(x-bx-bw/2)<=5 and abs(y-by-bh/2)<=5):return None
    tip=(1+dx,1+dy);other=(1-dx,1-dy)
    cells=sorted([tip,(1,1),other],key=lambda p:p[1])
    for cx,cy in ((x,y),(sx,ty) if (x,y)!=(sx,ty) else (x-2,y+2)):
        grid=[sample(cx+i*43,cy+j*43) for j in (-1,0,1) for i in (-1,0,1)]
        if audit is not None:audit.append(('blue_snow',cx,cy,grid))
        ice=[]
        for k,f in enumerate(grid):
            pt=k%3,k//3
            if pt==tip:
                if kind(f)!='G':return None
            elif pt in cells:
                if not f:return None
                m,d,s,g,e=f
                if not (180<=m<=205 and 12<=d<=28 and 74<=s<=105 and g<=4 and 7<=e<=19):return None
                ice.append(m)
            elif kind(f)!='.':return None
        if abs(ice[0]-ice[1])>5:return None
    pattern=code(('blue_snow',tip));score=book.score(level,pattern) if book and level is not None else 96
    if score<90:raise ValueError('历史实盘反例，暂停蓝冰斜牌纠错')
    return box,cells,[tip],dict(mode='blue_snow',pattern=pattern,score=score,grid=tuple(cells))


def white_tip(box,sx,ty,anchor,sample,kind,audit,book=None,level=None):
    # 仅限偏心双格残框，端点宝石与残框外角、槽位中心必须同时吻合。
    bx,by,bw,bh=box
    ax,ay=map(round,anchor)
    dx=1 if ax>sx else -1
    dy=1 if ay>ty else -1
    x,y=ax-43*dx,ay-43*dy
    if not (81<=bw<=91 and 81<=bh<=91 and abs(x-sx)<=10 and abs(y-ty)<=24
            and abs(bx+bw/2-x-21.5*dx)<=5 and abs(by+bh/2-y-21.5*dy)<=6):return None
    tip=(1+dx,1+dy);other=(1-dx,1-dy)
    cells=sorted([tip,(1,1),other],key=lambda t:t[1]);rect=(x-64,y-64,129,129)
    for d in (0,2):
        grid=[sample(x+43*i+d,y+43*j-d) for j in (-1,0,1) for i in (-1,0,1)]
        audit.append((rect,grid))
        for k,f in enumerate(grid):
            pt=k%3,k//3
            if pt in (other,(1,1)):
                if kind(f)=='W':continue
                if d and f and 230<=f[0]<=240 and 8<=f[1]<=12 and f[2]<=34 and f[3]==0 and 4<=f[4]<=7:continue
                return None
            if kind(f)!=('G' if pt==tip else '.'):return None
        if abs(grid[other[0]+3*other[1]][0]-grid[4][0])>5:return None
    pattern=code(('white_tip',tip));score=book.score(level,pattern) if book and level is not None else 96
    if score<90:raise ValueError('历史实盘反例，暂停斜三格纠错')
    return rect,cells,[tip],dict(mode='white_tip',pattern=pattern,score=score,grid=tuple(cells))


def white_column(box,sx,ty,anchors,sample,kind,book=None,level=None,audit=None):
    """单列上沿缺失时从底边反推中心；不使用断点补牌。"""
    if not box or len(anchors)!=1:return None
    bx,by,bw,bh=box
    x,y=round(bx+bw/2),by+bh-65
    ax,ay=anchors[0]
    if not (40<=bw<=48 and 106<=bh<=119 and abs(x-sx)<=11 and
            abs(y-ty)<=16 and abs(x-ax)<=4 and abs(y-ay)<=6):return None
    for d in (0,-2):
        def at(i,j):return sample(x+43*i+d,y+43*j-d)
        grid=[at(0,j) for j in (-1,0,1)]
        if audit is not None:audit.append(('column',x,y,d,grid))
        if list(map(kind,grid))!=['W','G','W']:return None
        if abs(grid[0][0]-grid[2][0])>5 or abs(grid[0][2]-grid[2][2])>7:return None
        for i in (-1,0,1):
            for j in range(-2,3):
                if not i and abs(j)<2:continue
                f=at(i,j)
                if not f or not (kind(f)=='.' or (f[0]<=221 and f[1]<=18 and f[3]<=4 and f[4]<=5)):
                    if audit is not None:audit.append(('column_ring',d,i,j,f))
                    return None
    cells=[(0,0),(0,1),(0,2)]
    pattern=code(('bottom_white',tuple(cells)))
    score=book.score(level,pattern) if book and level is not None else 96
    if score<90:raise ValueError('历史实盘反例，暂停白冰竖列纠错')
    return (x-21,y-64,43,129),cells,[(0,1)],dict(mode='bottom_white',pattern=pattern,score=score,grid=('W','G','W'))


def reconstruct(box,sx,ty,anchors,sample,kind,shape,book=None,level=None,audit=None):
    """宝石决定网格相位，穷举宽高和宝石行列，不依赖断点中的预期形状。"""
    if not anchors or len(anchors)>25:return None
    ax,ay=map(round,anchors[0]);hits={};cache={}
    def get(x,y):
        if (x,y) not in cache:cache[x,y]=sample(x,y)
        return cache[x,y]
    def empty(f):
        return f is not None and (kind(f)=='.' or (f[0]<=221 and f[1]<=18 and f[3]<=4 and f[4]<=5))
    # 仅在格心同时与宝石及槽位相符时才采样。不同宽高共享同一批像素。
    for w in range(1,6):
        for h in range(1,6):
            u=round((ax-sx)/43+(w-1)/2);v=round((ay-ty)/43+(h-1)/2)
            if not (0<=u<w and 0<=v<h):continue
            x=ax-u*43;y=ay-v*43
            if abs(x+21.5*(w-1)-sx)>11 or abs(y+21.5*(h-1)-ty)>18:continue
            rect=(x-21,y-21,w*43,h*43)
            if box:
                bx,by,bw,bh=box
                if not (rect[0]-7<=bx and rect[1]-7<=by and bx+bw<=rect[0]+43*w+7 and by+bh<=rect[1]+43*h+7):continue
            coords=[(i,j) for j in range(h) for i in range(w)]
            ring=[(i,j) for i in range(-1,w+1) for j in range(-1,h+1) if (i,j) not in coords]
            # 五格宽的侧边已经在相邻槽；只检查本槽内的外围。
            ring=[(i,j) for i,j in ring if abs(x+i*43-sx)<=110 and abs(y+j*43-ty)<=110]
            grids=[]
            for d in (0,2):
                def probe(i,j):return get(x+i*43+d,y+j*43-d)
                grid=[probe(*pt) for pt in coords]
                hit=shape(grid,w,h)
                reason=None
                if not hit or len(hit[0])<2 or len(hit[1])!=len(anchors):reason='grid'
                elif any(sum(abs(a-x-i*43)<=6 and abs(b-y-j*43)<=6 for a,b in anchors)!=1 for i,j in hit[1]):reason='anchor'
                else:
                    bad=next((pt for pt in ring if not empty(probe(*pt))),None)
                    if bad:reason=('ring',bad,probe(*bad))
                if reason:
                    if audit is not None and len(audit)<5:audit.append((rect,d,reason,grid))
                    break
                grids.append(tuple(map(kind,grid)))
            if len(grids)!=2 or grids[0]!=grids[1]:continue
            cells,gems=hit
            if not box:
                if len(gems)<2 or len(cells)<3:continue
                mode='missing'
            elif abs(bw-w*43)<=6 and abs(bh-h*43)<=6:
                # 完整轮廓只处理多读的孤立背景，不覆盖其他正常识别结果。
                raw=[get(round(bx+(i+.5)*bw/w),round(by+(j+.5)*bh/h)) for i,j in coords]
                if tuple(map(kind,raw))!=grids[0]:continue
                if isolated_snow(raw,w,h,kind,shape)!=hit:continue
                mode='snow';rect=box
            else:
                if max(w*43-bw,h*43-bh)<10:continue
                mode='clipped'
            # 相同几何形状共享经验，不按宝石的具体排列硬编码。
            pattern=code((mode,w,h,tuple(cells),len(gems)))
            score=book.score(level,pattern) if book and level is not None else 96
            hits[w,h,tuple(cells),tuple(gems)]=(rect,cells,gems,dict(mode=mode,pattern=pattern,score=score,grid=grids[0]))
    if len(hits)>1:raise ValueError('自适应纠错存在多个候选')
    if hits:
        result=next(iter(hits.values()))
        if result[-1]['score']<90:raise ValueError('历史实盘反例，暂停该纠错模式')
        return result
