"""Run one isolated, fully GPU-offloaded, single-slot llama.cpp experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import threading
import time
from urllib.request import Request,build_opener,ProxyHandler

HTTP=build_opener(ProxyHandler({}))

def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,path)

def get(url):
    with HTTP.open(url,timeout=5) as response:return json.load(response)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--model',type=Path,required=True)
    a.add_argument('--model-sha256',required=True)
    a.add_argument('--runtime',type=Path,required=True)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--indices',required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--port',type=int,default=18768)
    a.add_argument('--wait-seconds',type=int,default=3600)
    a.add_argument('--max-tokens',type=int,default=1024)
    a.add_argument('--alias',default='asa-qwen35-27b-q3km')
    a.add_argument('--thinking-output',action='store_true')
    args=a.parse_args()
    if not args.data.is_file():
        a.error('Evaluation input file must exist before loading a model')
    def interrupt(signum,frame):
        raise KeyboardInterrupt('Trial interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not gpu.isdigit():a.error('One explicit GPU index is required')
    control=args.out.with_name(args.out.name+'_control');control.mkdir(parents=True,exist_ok=False)
    write(control/'state.json',dict(status='waiting_for_verified_model_filename',model=str(args.model)))
    deadline=time.monotonic()+args.wait_seconds
    while not args.model.exists():
        if time.monotonic()>=deadline:raise TimeoutError('Model download did not finish')
        time.sleep(15)
    digest=hashlib.sha256()
    with args.model.open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''):digest.update(block)
    if digest.hexdigest()!=args.model_sha256:raise ValueError('Model SHA256 differs from pinned public artifact')
    write(control/'state.json',dict(status='model_integrity_verified',model=str(args.model)))
    runtime=json.loads(args.runtime.read_text(encoding='utf-8'))
    if runtime['version_exit_code']!=0 or runtime['help_exit_code']!=0:raise ValueError('Runtime was not bootstrapped successfully')
    free=subprocess.run(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    if int(free.stdout.strip())<22000:raise RuntimeError('Selected GPU is no longer idle')
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        check.bind(('127.0.0.1',args.port))
        if args.port==0:args.port=check.getsockname()[1]
    prefix=runtime['command_prefix'];base='http://127.0.0.1:'+str(args.port)
    server_directory=Path(prefix[-1]).parent
    server_env=os.environ.copy();server_env.pop('GGML_BACKEND_PATH',None)
    devices=subprocess.run(prefix+['--list-devices'],cwd=server_directory,env=server_env,
                           capture_output=True,text=True,timeout=60)
    write(control/'backend_discovery.json',dict(exit_code=devices.returncode,stdout=devices.stdout,stderr=devices.stderr))
    if devices.returncode!=0 or 'CUDA0:' not in devices.stdout:
        raise RuntimeError('CUDA backend discovery failed before model loading')
    alias=args.alias
    command=prefix+['--model',str(args.model),'--alias',alias,'--ctx-size','16384',
        '--parallel','1','--gpu-layers','99','--flash-attn','on','--no-context-shift',
        '--host','127.0.0.1','--port',str(args.port),'--no-webui','--jinja',
        '--reasoning','off','--reasoning-format','none','--chat-template-kwargs','{"enable_thinking":false}',
        '--no-cache-prompt','--threads','4','--threads-batch','8','--batch-size','1024','--ubatch-size','256']
    identity=dict(model_sha256=args.model_sha256,model_path=str(args.model),model_integrity_verified=True,
        model_bytes=args.model.stat().st_size,runtime=runtime,command=command,gpu=gpu,alias=alias,
        context_limit=16384,parallel_slots=1,full_original_evidence=True,training_performed=False,
        runtime_binary_sha256=hashlib.sha256(Path(prefix[-1]).read_bytes()).hexdigest(),server_ready=False)
    identity.update(server_working_directory=str(server_directory),backend_discovery=devices.stdout+devices.stderr)
    write(control/'identity.json',identity)
    stop=threading.Event();samples=[]
    def monitor(pid):
        with (control/'gpu_samples.jsonl').open('x',encoding='utf-8') as stream:
            while not stop.is_set():
                record=dict(unix=time.time())
                try:
                    value=subprocess.run(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                    fields=value.stdout.strip().split(',')
                    record.update(used_mib=int(fields[0]),free_mib=int(fields[1]),utilization=int(fields[2]))
                    samples.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
                except (ValueError,IndexError,subprocess.TimeoutExpired):pass
                stop.wait(1)
    with (control/'server.log').open('wb',buffering=0) as log:
        proc=subprocess.Popen(command,cwd=server_directory,env=server_env,stdout=log,stderr=subprocess.STDOUT)
        thread=threading.Thread(target=monitor,args=(proc.pid,),daemon=True);thread.start()
        identity['server_pid']=proc.pid
        write(control/'identity.json',identity)
        write(control/'state.json',dict(status='server_loading',pid=proc.pid))
        try:
            ready_deadline=time.monotonic()+600
            while True:
                if proc.poll() is not None:raise RuntimeError('Server exited while loading; see server.log')
                try:
                    health=get(base+'/health')
                    if health.get('status')=='ok':break
                except Exception:pass
                if time.monotonic()>ready_deadline:raise TimeoutError('Server readiness timeout')
                time.sleep(1)
            models=get(base+'/v1/models');props=get(base+'/props')
            if not any(x.get('id')==alias for x in models.get('data',[])):raise ValueError('Unexpected model on experiment port')
            if props.get('model_path') and Path(props['model_path'])!=args.model:raise ValueError('Server model path mismatch')
            identity.update(server_ready=True,server_models=models,server_properties=props)
            write(control/'identity.json',identity);write(control/'state.json',dict(status='ready',pid=proc.pid))
            # A synthetic transport/format probe is separate from evaluation data.
            prompt='<|im_start|>system\n只输出合法JSON。<|im_end|>\n<|im_start|>user\n只输出{"ok":true}。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            request=Request(base+'/completion',data=json.dumps(dict(prompt=prompt,n_predict=32,temperature=0,top_k=1,repeat_penalty=1.0,stream=False,cache_prompt=False,return_tokens=True)).encode(),headers={'Content-Type':'application/json'})
            with HTTP.open(request,timeout=120) as response:smoke=json.load(response)
            write(control/'smoke_response.json',smoke)
            if json.loads(smoke.get('content',''))!={'ok':True}:raise ValueError('Synthetic JSON probe failed')
            generate_command=[sys.executable,'-u',str(Path(__file__).with_name('generate_llama.py')),
                '--data',str(args.data),'--indices',args.indices,'--identity',str(control/'identity.json'),
                '--out',str(args.out),'--endpoint',base+'/completion','--max-tokens',str(args.max_tokens)]
            if args.thinking_output:generate_command.append('--thinking-output')
            subprocess.run(generate_command,check=True)
            write(control/'state.json',dict(status='generation_completed',pid=proc.pid))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            stop.set();thread.join(timeout=7)
            write(control/'resource_receipt.json',dict(server_pid=proc.pid,server_exit_code=proc.returncode,
                gpu=gpu,samples=len(samples),max_gpu_used_mib=max((x['used_mib'] for x in samples),default=None),
                min_gpu_free_mib=min((x['free_mib'] for x in samples),default=None),system_modified=False))

if __name__=='__main__':main()
