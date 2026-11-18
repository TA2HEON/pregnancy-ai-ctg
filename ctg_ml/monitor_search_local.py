"""Run all three local searches in fresh folders with a loopback-only dashboard."""
from datetime import datetime
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import json
import sys
import threading
import time
import uuid
import webbrowser
from monitor_local import QuietHandler

ROOT=Path(__file__).resolve().parent


def main():
    root=ROOT/'runs'/('advanced_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);root.mkdir()
    page='''<!doctype html><meta charset="utf-8"><title>CTG 로컬 확장 학습</title><style>body{font-family:Malgun Gothic;background:#101722;color:white;padding:24px}a{color:#75c8ff;margin-right:24px}iframe{width:100%;height:82vh;border:0}</style><h1>CTG 로컬 확장 학습</h1><p>세 실험을 차례로 실행합니다. 학습은 이 PC에서만 진행됩니다. 다음 실험은 앞 실험이 끝난 후 시작됩니다.</p><p><a href="classical/" target="monitor">특징 모델</a><a href="fusion/" target="monitor">CNN 결합</a><a href="catboost/" target="monitor">CatBoost</a></p><iframe name="monitor" src="classical/"></iframe>'''
    (root/'index.html').write_text(page,encoding='utf-8')
    for name in ['classical','fusion','catboost']:
        (root/name).mkdir();(root/name/'index.html').write_text((ROOT/'search_dashboard.html').read_text(encoding='utf-8'),encoding='utf-8')
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}/';print(url,flush=True);print(root,flush=True);webbrowser.open(url)
    process=None
    jobs=[('search_local_models.py',['--output',str(root/'classical')]),
          ('audit_model_search.py',['--run',str(root/'classical')]),
          ('search_fusion_local.py',['--output',str(root/'fusion'),'--source',str(root/'classical')]),
          ('audit_model_search.py',['--run',str(root/'fusion'),'--source',str(root/'classical')]),
          ('search_catboost_local.py',['--output',str(root/'catboost'),'--source',str(root/'classical')]),
          ('audit_model_search.py',['--run',str(root/'catboost'),'--source',str(root/'classical')])]
    try:
        with (root/'console.log').open('w',encoding='utf-8') as log:
            for script,args in jobs:
                process=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],cwd=ROOT,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                if process.wait():raise RuntimeError(f'{script} failed; see {root / "console.log"}')
        print('All local training and audits complete. Ctrl+C closes dashboard.',flush=True)
        while True:time.sleep(1)
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:process.terminate();process.wait()
        for path in root.glob('*/status.json'):
            data=json.loads(path.read_text(encoding='utf-8'))
            if data['status'] in ['preparing','training','evaluating']:
                data.update(status='failed',message='사용자가 실행을 중단했습니다.',updated_at=time.time())
                path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    finally:server.shutdown();server.server_close()


if __name__=='__main__':main()
