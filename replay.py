"""Replay the last recorded plan or a selected step, without desktop access."""
import argparse,json
from pathlib import Path
import ice_auto as core


def replay(path,step=None,session=None):
    plan=None; last=None; reason=None; result=None; drag=None
    with Path(path).open(encoding='utf-8-sig',errors='replace') as f:
        for line in f:
            if '@ICE ' not in line:continue
            try:e=json.loads(line.split('@ICE ',1)[1])
            except ValueError:continue
            if not isinstance(e,dict) or e.get('schema')!=1:continue
            if session and e.get('session')!=session:continue
            kind=e['event']
            if kind=='plan':
                if step is not None and e['step']!=step:
                    if plan:break
                    continue
                plan=e;last=reason=result=drag=None
            elif plan and e['session']==plan['session']:
                if kind=='vision':last=e['actual']
                if kind=='drag':drag=e;last=None
                if kind=='outcome':result=e['classification'];last=e['observed'] or last
                if kind in ('fault','rejected','end'):reason=e['reason']
    if not plan:raise SystemExit('未找到所选规划事件，请检查日志是否完整或搜索 rejected / fault。')
    state=plan['state'];bd=state['board'];ps=core.unpack_cards([p['cells'] for p in state['pieces']])
    print('会话',plan['session'],'关卡指纹',plan['level'],'步数',plan['step'],'手牌',core.cards(ps))
    core.plan.show(bd,'落子前')
    history=None
    if plan['level']:
        history=core.LiveMemory.__new__(core.LiveMemory);history.history=core.History();history.key=int(plan['level'],16)
        history.records=plan['records'];history.refresh()
    mv=core.choose(bd,ps,history);print('原规划 / 复算（零基）',plan['move'],mv)
    if plan['move']:
        i,c,r,_=plan['move'];pred,lines=core.plan.apply(bd,ps[i]['cells'],c,r);core.plan.show(pred,'预测结果');print('消除',lines)
        if drag:
            d=drag['checkpoint'];print('抓取',d['src'],'目标',d['end'],'尝试',d['attempt'],'预测吻合',d['predicted']==pred)
            if last:
                core.plan.show(last['board'],'最后读盘（不一定稳定）');print('差异',[f'r{y+1}c{x+1}' for y in range(8) for x in range(8) if pred[y][x]!=last['board'][y][x]])
    print('结果',result,'最近诊断',reason)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('log');cli.add_argument('--step',type=int);cli.add_argument('--session')
    args=cli.parse_args();replay(args.log,args.step,args.session)
