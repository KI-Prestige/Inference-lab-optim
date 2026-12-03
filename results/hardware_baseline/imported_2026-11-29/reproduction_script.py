"""Repeat the A100 microbenchmarks. Does not run automatically in the checkpoint notebook."""
import argparse, csv, json, logging, platform, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    import torch
    import numpy as np
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(); p.add_argument('--drive',type=Path); p.add_argument('--size',type=int,default=8192); p.add_argument('--iterations',type=int,default=50); p.add_argument('--warmup',type=int,default=10); p.add_argument('--buffer-elements',type=int,default=256*1024*1024); args=p.parse_args()
    if min(args.size,args.iterations,args.buffer_elements)<1 or args.warmup<0: raise ValueError('Invalid benchmark configuration')
    out=ROOT/'results'/'hardware_baseline'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    shutil.copy2(__file__,out/'experiment.py')
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(out/'execution.log'),logging.StreamHandler(sys.stdout)],format='%(asctime)s %(message)s')
    log=logging.getLogger(__name__)
    for cmd,file in [(['nvidia-smi','-q'],'nvidia_smi.txt'),([sys.executable,'-m','pip','list','--format=json'],'environment.json')]:
        result=subprocess.run(cmd,capture_output=True,text=True); (out/file).write_text(result.stdout+result.stderr)
    assert torch.cuda.is_available(), 'GPU unavailable'
    gpu=torch.cuda.get_device_properties(0); vram=gpu.total_memory/2**30
    if 'A100' not in gpu.name or not 38<vram<42: raise RuntimeError('Reference values scoped to A100 40GB')
    torch.set_float32_matmul_precision('highest'); torch.manual_seed(42)
    hw=dict(gpu=gpu.name,vram_gib=vram,compute_capability=list(torch.cuda.get_device_capability()),python=platform.python_version(),pytorch=torch.__version__,cuda=torch.version.cuda,matmul_precision=torch.get_float32_matmul_precision())
    (out/'hardware.json').write_text(json.dumps(hw,indent=2))
    def timed(op):
        for _ in range(args.warmup): op()
        torch.cuda.synchronize(); start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True); start.record()
        for _ in range(args.iterations): op()
        end.record(); torch.cuda.synchronize(); return start.elapsed_time(end)/1000
    compute=[]; n=args.size
    for name,dtype,peak in [('FP32',torch.float32,19.5),('FP16',torch.float16,312),('BF16',torch.bfloat16,312)]:
        a=torch.randn(n,n,device='cuda',dtype=dtype); b=torch.randn_like(a); c=torch.empty_like(a)
        elapsed=timed(lambda: torch.mm(a,b,out=c)); latency=elapsed/args.iterations; perf=2*n**3/latency/1e12
        compute.append(dict(precision=name,latency_ms=latency*1000,measured_tflops=perf,theoretical_tflops=peak,efficiency_percent=perf/peak*100)); log.info('%s %.2f TFLOPS',name,perf)
        del a,b,c; torch.cuda.empty_cache()
    a=torch.randn(args.buffer_elements,device='cuda'); b=torch.empty_like(a); elapsed=timed(lambda: b.copy_(a)); size=a.numel()*a.element_size(); bandwidth=2*size*args.iterations/elapsed/1e9
    memory=dict(buffer_size_gib=size/2**30,measured_bandwidth_gbps=bandwidth,theoretical_bandwidth_gbps=1555,efficiency_percent=bandwidth/1555*100,elapsed_seconds=elapsed); del a,b
    fp16=compute[1]['measured_tflops']; ridge=fp16*1000/bandwidth
    results=dict(experiment='hardware_baseline',hardware=hw,configuration=dict(matrix_size=n,iterations=args.iterations,warmup=args.warmup,buffer_elements=args.buffer_elements),compute=compute,memory=memory,roofline=dict(fp16_ridge_point_flops_per_byte=ridge))
    (out/'results.json').write_text(json.dumps(results,indent=2))
    for filename,rows in [('results.csv',compute),('memory_bandwidth.csv',[memory])]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    x=np.arange(3); plt.bar(x-.18,[v['measured_tflops'] for v in compute],.36,label='Measured'); plt.bar(x+.18,[v['theoretical_tflops'] for v in compute],.36,label='Theoretical'); plt.xticks(x,[v['precision'] for v in compute]); plt.ylabel('TFLOPS'); plt.legend(); plt.tight_layout(); plt.savefig(out/'compute_performance.png',dpi=160); plt.close()
    plt.bar(['Measured','Theoretical'],[bandwidth,1555]); plt.ylabel('GB/s'); plt.tight_layout(); plt.savefig(out/'memory_bandwidth.png',dpi=160); plt.close()
    intensity=np.logspace(-1,4,500); plt.loglog(intensity,np.minimum(fp16,bandwidth/1000*intensity)); plt.axvline(ridge,ls='--'); plt.xlabel('FLOPs/byte'); plt.ylabel('TFLOPS'); plt.tight_layout(); plt.savefig(out/'roofline.png',dpi=160); plt.close()
    log.info('Bandwidth %.2f GB/s; ridge %.2f FLOPs/byte; saved %s',bandwidth,ridge,out)
    if args.drive:
        if not args.drive.is_dir(): raise RuntimeError('Persistent root unavailable')
        shutil.copytree(out,args.drive/out.relative_to(ROOT),dirs_exist_ok=True)

if __name__=='__main__': main()
