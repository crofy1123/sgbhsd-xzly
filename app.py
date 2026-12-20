import ctypes, sys, threading, queue, traceback, contextlib, shutil, logging, uuid
from logging.handlers import RotatingFileHandler
from types import SimpleNamespace
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import updates as up

user=ctypes.windll.user32
BG='#f1f5fa'; INK='#183047'; BLUE='#155cba'

class Stream:
    def __init__(self,emit):
        self.emit=emit; self.buffer=''
    def write(self,text):
        self.buffer+=text
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if line.strip(): self.emit(line)
        return len(text)
    def flush(self):
        if self.buffer: self.emit(self.buffer); self.buffer=''
    def isatty(self): return False

class App:
    def __init__(self,root):
        self.root=root; self.events=queue.Queue(); self.cancel=threading.Event()
        self.running=self.busy=self.closing=False; self.popup=None; self.keys={}
        self.log=up.HOME/'logs'/'run.log'; self.log.parent.mkdir(exist_ok=True)
        self.handler=RotatingFileHandler(self.log,maxBytes=2*1024**2,backupCount=4,encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(asctime)s  %(message)s','%Y-%m-%d %H:%M:%S'))
        self.logger=logging.getLogger('ice'); self.logger.setLevel(logging.INFO);self.logger.addHandler(self.handler)
        root.title('雪筑连营  ·  '+up.VERSION); root.resizable(False,False);root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.apply_pending_profile()
        body=tk.Frame(root,bg=BG,padx=19,pady=17);body.pack()
        tk.Label(body,text='请将游戏保持在雪筑连营界面',bg=BG,fg=BLUE,font=('Microsoft YaHei UI',10,'bold')).grid(row=4,column=0,columnspan=2,pady=(9,0))
        self.state=tk.StringVar(value='就绪')
        tk.Label(body,textvariable=self.state,bg=BG,fg=INK,font=('Microsoft YaHei UI',10,'bold'),anchor='w',width=32).grid(row=0,column=0,columnspan=2,sticky='ew',pady=(0,10))
        def button(text,fn,r,c,color='white',fg=INK):
            b=tk.Button(body,text=text,command=fn,relief='flat',bd=0,bg=color,fg=fg,activebackground='#d8e7fa',font=('Microsoft YaHei UI',10),width=14,pady=9,cursor='hand2')
            b.grid(row=r,column=c,padx=4,pady=4,sticky='ew');return b
        self.start_btn=button('开始    F8',self.start,1,0,BLUE,'white')
        self.stop_btn=button('停止    F9',self.stop,1,1,'#ffe7e4','#a33228');self.stop_btn.config(state='disabled')
        button('保存日志',self.save,2,0);self.update_btn=button('检查更新',lambda:self.check(True),2,1)
        self.bar=ttk.Progressbar(body,maximum=100); self.body=body
        root.after(50,self.tick);root.after(400,lambda:self.check(False))

    def apply_pending_profile(self):
        incoming=up.HOME/'profile.incoming.zip'
        if not incoming.exists():return
        try:
            import baseline as pf
            cfg=up.config()
            mode=cfg.get('profile_mode','merge')
            if mode not in ('merge','replace','init-only'):
                mode='merge'
            applied=pf.apply_archive(incoming,up.HOME,mode)
            self.emit('学习经验已更新（'+mode+'）：'+'，'.join(f'{n} {c}条' for n,c,_ in applied))
        except Exception as exc:
            self.emit('学习经验更新失败，已保留原文件：'+str(exc))
        finally:
            incoming.unlink(missing_ok=True)

    def post(self,*event): self.events.put(event)
    def emit(self,line):
        self.logger.info(line);self.post('line',line)
    def overlay(self):
        top=self.popup=tk.Toplevel(self.root);top.withdraw();top.overrideredirect(True)
        top.attributes('-topmost',True);top.attributes('-alpha',.82)
        width=min(370,max(130,(self.root.winfo_screenwidth()-int(self.root.winfo_screenheight()*.56))//2-20))
        self.overlay_width=width
        top.geometry(f'{width}x300+8+{max(5,(self.root.winfo_screenheight()-300)//2)}')
        tk.Label(top,text='程序已接管鼠标，请勿移动鼠标',bg='#823809',fg='white',font=('Microsoft YaHei UI',10,'bold'),wraplength=width-10,pady=6).pack(fill='x')
        top.config(bg='#0c2034');tk.Label(top,text='运行日志                            F9 停止',anchor='w',bg='#123756',fg='#aee6ff',padx=12,pady=7).pack(fill='x')
        self.text=tk.Text(top,wrap='char',bg='#0c2034',fg='#e1edf8',font=('Microsoft YaHei UI',9),bd=0,padx=10,pady=6,state='disabled');self.text.pack(fill='both',expand=True)
        top.update_idletasks();hwnd=user.GetParent(top.winfo_id());user.SetWindowLongW(hwnd,-20,user.GetWindowLongW(hwnd,-20)|0x08000020);top.deiconify()

    def start(self):
        if self.running or self.closing or self.busy=='download' or self.root.grab_current(): return
        self.cancel.clear();self.running=True;self.state.set('程序已接管鼠标，请勿移动鼠标');self.overlay()
        self.emit('程序已接管鼠标，请勿移动鼠标 · F9 停止')
        self.start_btn.config(state='disabled');self.stop_btn.config(state='normal');self.update_btn.config(state='disabled')
        self.emit('请将游戏保持在雪筑连营界面')
        self.emit('开始运行 '+up.VERSION)
        try:
            self.trace_id=uuid.uuid4().hex[:12]
            threading.Thread(target=self.worker,daemon=True).start()
        except Exception as exc:
            self.logger.exception('启动工作线程失败')
            self.post('done','启动失败：'+str(exc))

    def worker(self):
        stream=Stream(self.emit);reason='运行结束'
        try:
            with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                import pythoncom
                pythoncom.CoInitialize()
                import ice_auto
                ice_auto.trace_sink=self.logger.info
                ice_auto.trace_session=self.trace_id
                ice_auto.trace('start',version=up.VERSION,steps=5000,retries=100,drag_retries=4,learn=True,opencv=ice_auto.cv2.__version__)
                if not self.cancel.is_set():
                    ice_auto.run(SimpleNamespace(play=True,learn=True,steps=5000,retries=100,drag_retries=4,
                        level=None,stop_at=None,image=None,partial=False,resume_key=None,stop_on_win=False,
                        fresh=False,confirm_board=self.confirm_board,no_vision=False,data_dir=up.HOME,cancel=self.cancel,on_window=self.on_window))
        except SystemExit as e: reason=str(e)
        except Exception as e:
            reason=str(e);self.emit(traceback.format_exc())
        finally:
            if 'pythoncom' in locals(): pythoncom.CoUninitialize()
            stream.flush();reason='已停止' if self.cancel.is_set() else reason
            if 'ice_auto' in locals():ice_auto.trace('end',reason=reason)
            self.emit(reason);self.post('done',reason)

    def confirm_board(self):
        answer=queue.Queue()
        self.post('confirm_board',answer)
        while not self.cancel.is_set():
            try:return answer.get(timeout=.1)
            except queue.Empty:pass
        return False

    def on_window(self,box):
        ready=threading.Event()
        self.post('position',box,ready)
        if not ready.wait(3):
            raise SystemExit('悬浮窗定位超时')

    def stop(self):
        if self.running:
            self.cancel.set();self.state.set('正在安全停止…')
    def close(self):
        if self.busy=='download': return
        self.closing=True;self.stop()
        if not self.running:self.root.destroy()
    def save(self):
        from datetime import datetime
        name=datetime.now().strftime('IceDesk-%Y%m%d-%H%M%S-%f.log')
        path=self.log.with_name(name) if self.running else filedialog.asksaveasfilename(initialfile=name,defaultextension='.log',filetypes=[('运行日志','*.log')])
        if not path:return
        dest=Path(path).resolve()
        files=[self.log.with_name('run.log.'+str(i)) for i in range(4,0,-1)]+[self.log]
        try:
            if dest in files or dest.suffix.lower()!='.log':raise OSError('请另选 .log 文件，不要覆盖运行中的日志')
            self.handler.acquire()
            try:
                self.handler.flush()
                with dest.open('wb') as out:
                    for src in files:
                        if src.is_file():
                            with src.open('rb') as inp:shutil.copyfileobj(inp,out)
            finally:self.handler.release()
            if self.running:
                self.emit('日志已保存至：'+str(dest))
                tip=tk.Label(self.popup,text='日志已保存至：\n'+str(dest),wraplength=max(110,self.popup.winfo_width()-20),bg='#124a51',fg='white',pady=8)
                tip.place(x=0,y=0,relwidth=1);tip.after(8000,tip.destroy)
            else:
                self.state.set('日志已保存');messagebox.showinfo('保存成功','日志已保存至：\n'+str(dest),parent=self.root)
        except OSError as exc:
            if self.running:self.emit('保存失败：'+str(exc))
            else:messagebox.showerror('保存失败',str(exc))

    def check(self,manual):
        if self.busy:return
        self.busy='check';self.update_btn.config(state='disabled')
        def work():
            try:
                cfg=up.config()
                if not cfg.get('repository'):
                    self.post('message',manual,'未配置仓库，请填写同目录 config.json 的 repository。');return
                info=up.check(cfg,lambda s:self.post('status','检查更新 · '+s))
                if info:self.post('offer',cfg,info)
                else:self.post('message',manual,'已是最新版本')
            except Exception as e:self.post('message',manual,str(e))
        threading.Thread(target=work,daemon=True).start()

    def download(self,cfg,info):
        self.busy='download';self.start_btn.config(state='disabled');self.bar['value']=0
        self.bar.grid(row=3,column=0,columnspan=2,sticky='ew',pady=7)
        def work():
            try:
                dest,prof=up.download(cfg,info,lambda s:self.post('status','下载更新 · '+s),lambda p:self.post('progress',p))
                self.post('install',dest,prof)
            except Exception as e:self.post('message',True,str(e))
        threading.Thread(target=work,daemon=True).start()

    def reset_update(self):
        self.busy=False;self.bar.grid_remove()
        if not self.running:
            self.state.set('就绪');self.start_btn.config(state='normal');self.update_btn.config(state='normal')

    def tick(self):
        for key,fn in [(0x78,self.stop),(0x77,self.start)]:
            down=bool(user.GetAsyncKeyState(key)&0x8000)
            if down and not self.keys.get(key):fn()
            self.keys[key]=down
        for _ in range(100):
            try:kind,*a=self.events.get_nowait()
            except queue.Empty:break
            if kind=='position':
                (x,y,w,h),ready=a
                right=self.root.winfo_screenwidth()-self.overlay_width-8
                if x<8+self.overlay_width and x+w>8:
                    if right>=x+w:
                        self.popup.geometry(f'+{right}+{max(5,(self.root.winfo_screenheight()-300)//2)}')
                    else:
                        self.popup.withdraw()
                self.root.update_idletasks()
                ready.set()
            elif kind=='line' and self.popup:
                t=self.text;t.config(state='normal');t.insert('end',a[0]+'\n');t.delete('1.0','end-160lines');t.see('end');t.config(state='disabled')
            elif kind=='confirm_board':
                ok=False
                try:
                    if not self.cancel.is_set():
                        self.state.set('等待确认：旧断点与盘面不符')
                        ok=messagebox.askyesno('从当前盘面继续？','三轮读盘一致，但与旧断点不符。若已换局或手动推进，请选“是”备份旧断点并重新规划。\n\n选“是”后请在 15 秒内用 Alt+Tab 切回游戏，程序会重新核对并接管鼠标。\n不确定请选“否”，保留断点并停止。',default='no',parent=self.root)
                        if ok:self.state.set('请切回游戏，复核后自动接管鼠标')
                finally:a[0].put(ok)
            elif kind=='done':
                self.running=False;self.popup.destroy();self.popup=None;self.state.set(a[0][:23]);self.start_btn.config(state='normal');self.stop_btn.config(state='disabled')
                if not self.busy:self.update_btn.config(state='normal')
                if self.closing:self.root.destroy();return
            elif kind=='status' and not self.running:self.state.set(a[0])
            elif kind=='progress':self.bar['value']=a[0]
            elif kind in ('offer','message'):
                if self.running and (kind=='offer' or a[0]):self.post(kind,*a);break
                if kind=='offer':
                    if messagebox.askyesno('发现新版本',f"{up.VERSION} → {a[1]['version']}\n下载并验证更新后重启？",parent=self.root):self.download(*a)
                    else:self.reset_update()
                else:
                    self.reset_update();self.logger.info(a[1])
                    if a[0]:messagebox.showinfo('检查更新',a[1])
            elif kind=='install':
                try:up.install(a[0],a[1] if len(a)>1 else None);self.root.destroy();return
                except Exception as e:self.reset_update();messagebox.showerror('更新失败',str(e))
        self.root.after(45,self.tick)

if __name__=='__main__':
    user.SetProcessDPIAware()
    root=tk.Tk()
    if '--self-test' in sys.argv:
        root.withdraw()
        try:
            import ice_auto,sgbhsd_bot,pywinauto
            from rapidocr_onnxruntime import RapidOCR
            RapidOCR();up.config();app=App(root)
            import time
            reached=threading.Event()
            def dry_run(args):
                import game_window
                args.on_window((126,22,730,1343))
                if args.play and args.learn and game_window.physical((365,672),(365,672),(730,1344))==(182,336): reached.set()
            ice_auto.run=dry_run  # 仅自检：禁止进入真实游戏操作
            app.check=lambda manual: None
            app.keys={0x77:True,0x78:True}
            app.start()
            deadline=time.monotonic()+15
            while app.running and time.monotonic()<deadline:
                root.update();time.sleep(.02)
            if app.running or not reached.is_set() or app.state.get()!='运行结束':
                raise RuntimeError('启动链路自检失败：'+app.state.get())
            app.emit('启动链路自检通过');root.destroy()
        except Exception:
            (up.HOME/'selftest-error.log').write_text(traceback.format_exc(),encoding='utf8');sys.exit(1)
    else:
        app=App(root);root.mainloop()
