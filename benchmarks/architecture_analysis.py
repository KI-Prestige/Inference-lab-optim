import argparse, csv, json, os, shutil
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def analyze(config, element_bytes=2):
    if config.get('model_type') not in ('qwen3_moe','qwen3'):
        raise ValueError('Formula is scoped to conventional Qwen3 attention; hybrid/MLA needs a separate model.')
    layers=config['num_hidden_layers']; heads=config['num_attention_heads']; kv=config['num_key_value_heads']
    hidden=config['hidden_size']; dim=config.get('head_dim') or hidden//heads
    per_token=2*layers*kv*dim*element_bytes
    return dict(layers=layers, hidden_size=hidden, attention_heads=heads, kv_heads=kv, head_dimension=dim, experts=config.get('num_experts'), active_experts=config.get('num_experts_per_tok'), kv_cache_bytes_per_token=per_token, element_bytes=element_bytes, contexts=[dict(context_tokens=s,kv_cache_mib=per_token*s/2**20) for s in [512,1024,2048,4096,8192,16384]])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--drive',type=Path,default=None); args=p.parse_args()
    registry=json.loads((ROOT/'model_registry.json').read_text()); config=json.loads((Path(registry['local_path'])/'config.json').read_text())
    a=analyze(config); a.update(model=registry['model_id'],revision=registry['revision'])
    out=ROOT/'results'/'architecture_analysis'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    (out/'results.json').write_text(json.dumps(a,indent=2)); (out/'config.json').write_text(json.dumps(config,indent=2)); shutil.copy2(__file__,out/'experiment.py')
    rows=a['contexts']
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    # Colab exports its inline backend, which is unavailable in the isolated environment.
    os.environ['MPLBACKEND'] = 'Agg'
    import matplotlib.pyplot as plt
    plt.plot([x['context_tokens'] for x in rows],[x['kv_cache_mib'] for x in rows],marker='o'); plt.xlabel('Context tokens'); plt.ylabel('FP16 KV cache (MiB per sequence)'); plt.tight_layout(); plt.savefig(out/'kv_cache.png',dpi=160); plt.close()
    if args.drive:
        if not args.drive.is_dir(): raise RuntimeError('Persistent root unavailable')
        shutil.copytree(out,args.drive/out.relative_to(ROOT),dirs_exist_ok=True)
    print(json.dumps(a,indent=2)); print('Saved:',out)

if __name__=='__main__': main()
