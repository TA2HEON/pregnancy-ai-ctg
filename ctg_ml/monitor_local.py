"""User launcher: loopback-only dashboard plus optional local training subprocess."""
import argparse
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser

ROOT=Path(__file__).resolve().parent


def snapshot(root):
    state=json.loads((root/'status.json').read_text(encoding='utf-8'))
    html=(ROOT/'training_dashboard.html').read_text(encoding='utf-8')
    fetch="const response=await fetch('status.json?t='+Date.now(),{cache:'no-store'});if(!response.ok)throw Error(response.status);state=await response.json();"
    html=html.replace(fetch,'state='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';')
    html=html.replace('refresh();setInterval(refresh,1000);','refresh();')
    html=html.replace('LOCAL ONLY · 127.0.0.1 · 외부 전송 없음','저장된 학습 결과 · 실시간 화면 아님 · 외부 전송 없음')
    (root/'training_snapshot.html').write_text(html,encoding='utf-8')


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        super().end_headers()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true')
    p.add_argument('--run-dir');p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--models',nargs='+',choices=['cnn','resnet'],default=['cnn','resnet'])
    p.add_argument('--learning-rate',type=float,default=.001)
    a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    if a.train:
        root=ROOT/'runs'/('neural_cv5_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        root.mkdir(parents=True)
        (ROOT/'runs/latest_neural_cv.json').write_text(json.dumps({'run_dir':str(root)},ensure_ascii=False),encoding='utf-8')
    elif a.run_dir:root=Path(a.run_dir).resolve()
    else:
        pointer=ROOT/'runs/latest_neural_cv.json'
        root=Path(json.loads(pointer.read_text(encoding='utf-8'))['run_dir']) if pointer.exists() else ROOT/'runs/neural_cv5_local_v1'
    if not root.is_dir():raise FileNotFoundError(root)
    shutil.copyfile(ROOT/'training_dashboard.html',root/'index.html')
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}/'
    print('Local dashboard: '+url,flush=True);print('Results: '+str(root),flush=True)
    webbrowser.open(url)
    process=None
    try:
        if a.train:
            with (root/'console.log').open('w',encoding='utf-8') as log:
                process=subprocess.Popen([sys.executable,'-u',str(ROOT/'evaluate_neural_local.py'),'--output',str(root),'--epochs',str(a.epochs),'--learning-rate',str(a.learning_rate),'--models',*a.models],
                    cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                for line in process.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                code=process.wait()
            if (root/'status.json').exists():snapshot(root)
            if code:print(f'Training failed (exit {code}); see console.log.',flush=True)
            else:print('Training complete. Dashboard stays open. Ctrl+C closes this local server.',flush=True)
        else:print('Viewing saved run. No training is started. Ctrl+C closes this local server.',flush=True)
        while True:time.sleep(1)
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:
            process.terminate();process.wait()
            status=root/'status.json'
            if status.exists():
                data=json.loads(status.read_text(encoding='utf-8'));data.update(status='failed',message='사용자가 실행을 중단했습니다.',updated_at=time.time())
                status.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
                snapshot(root)
    finally:server.shutdown();server.server_close()


if __name__=='__main__':main()
