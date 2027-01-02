"""学习经验基线包：把仓库基线与本机经验合并，不覆盖运行中积累的数据。"""
import hashlib, os, struct, zipfile
from pathlib import Path

# 文件名 -> (单条记录字节数, 固定容量上限)
LIVE_LIMIT=8192
GRIP_LIMIT=8192
VISION_LIMIT=32768
FORMATS={
    'ice_live.bin':(29,LIVE_LIMIT),
    'ice_levels.bin':(29,LIVE_LIMIT),
    'ice_grips.bin':(7,GRIP_LIMIT),
    'ice_vision.bin':(22,VISION_LIMIT),
    'ice_vision_levels.bin':(22,VISION_LIMIT),
}


def records(data,size):
    if len(data)%size:
        raise ValueError('经验文件长度异常')
    return [data[i:i+size] for i in range(0,len(data),size)]


def merge(path,base,mode='merge'):
    """合并基线到本机文件。返回 (记录数, 处理说明)。"""
    size,limit=FORMATS[Path(path).name]
    local=path.read_bytes() if path.exists() else b''
    incoming=Path(base).read_bytes()
    if mode=='replace':
        result=records(incoming,size)[-limit:]
        how='仓库基线覆盖本机'
    elif mode=='init-only' and local:
        return (len(records(local,size)),'保留本机已有经验')
    else:
        seen=set(); merged=[]
        # 基线在前，本机在后：容量不足时优先保留本机较新记录。
        for row in records(incoming,size)+records(local,size):
            if row not in seen:
                seen.add(row); merged.append(row)
        result=merged[-limit:]
        how='合并去重' if local else '首次写入基线'
    tmp=path.with_name(path.name+'.merge.tmp')
    tmp.write_bytes(b''.join(result))
    os.replace(tmp,path)
    return len(result),how


def pack(folder,output):
    source=Path(folder)
    files=sorted(p for p in source.iterdir() if p.name in FORMATS)
    if not files:
        raise ValueError('基线目录中没有经验文件')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.name)
    return files


def digest(archive):
    return hashlib.sha256(Path(archive).read_bytes()).hexdigest()


def verify(archive,expected):
    if digest(archive)!=expected:
        raise ValueError('基线包校验失败')


def apply_archive(archive,home,mode='merge'):
    applied=[]
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if any(n not in FORMATS for n in names):
            raise ValueError('基线包包含未知文件')
        for name in names:
            data=z.read(name)
            size,_=FORMATS[name]
            if len(data)%size:
                raise ValueError('基线记录长度异常：'+name)
            base=Path(home)/(name+'.base.tmp')
            base.write_bytes(data)
            try:
                count,how=merge(Path(home)/name,base,mode)
            finally:
                base.unlink(missing_ok=True)
            applied.append((name,count,how))
    return applied
