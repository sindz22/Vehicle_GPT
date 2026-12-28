"""Bounded, resumable coverage probe; never overwrites the original experiment."""
import argparse, concurrent.futures, csv, hashlib, subprocess
from pathlib import Path
import pandas as pd
from acquire import base, cols, url

p=argparse.ArgumentParser(); p.add_argument('raw_directory',type=Path); p.add_argument('--include-previous',action='store_true'); p.add_argument('--limit',type=int,default=8); p.add_argument('--timeout',type=int,default=20); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
args.raw_directory.mkdir(parents=True,exist_ok=True)
previous=set(pd.read_csv(base/'verified.csv').file)
remaining=[]
for line in (base/'checksum.sha512').read_text().splitlines():
    digest,name=line.split(); name=name.split(chr(92))[-1]
    if args.include_previous or name not in previous: remaining.append((digest,name))
remaining.sort(key=lambda x:int(x[1].split('_')[-1].split('.')[0]))

def probe(entry):
    digest,name=entry; dst=args.raw_directory/name; tmp=dst.with_suffix('.part')
    row=dict(file=name,status='not verified',rows='',power_complete_rows='',temperature_complete_rows='',time_min='',time_max='',time_monotonic='',speed_min='',speed_max='',voltage_min='',voltage_max='',current_min='',current_max='',temperature_min='',temperature_max='',detail='')
    try:
        if not dst.exists() or hashlib.sha512(dst.read_bytes()).hexdigest()!=digest:
            r=subprocess.run(['curl','--connect-timeout','8','--max-time',str(args.timeout),'--max-filesize','250000000','-fsSL',url+name,'-o',str(tmp)],capture_output=True,text=True)
            if r.returncode: raise RuntimeError(r.stderr.strip() or f'curl exit {r.returncode}')
            if hashlib.sha512(tmp.read_bytes()).hexdigest()!=digest: raise ValueError('SHA-512 mismatch')
            tmp.replace(dst)
        d=pd.read_csv(dst,usecols=lambda col:col in cols).reindex(columns=cols).apply(pd.to_numeric,errors='coerce')
        row.update(status='checksum verified',rows=len(d),power_complete_rows=len(d.dropna(subset=cols[:4])),temperature_complete_rows=len(d.dropna(subset=cols[:2]+[cols[-1]])),time_monotonic=bool(d.time.is_monotonic_increasing))
        for k,c in zip(['time','speed','voltage','current','temperature'],cols):
            row[k+'_min']=d[c].min(); row[k+'_max']=d[c].max()
        row['detail']='Coverage only; units, sign convention and model eligibility require separate validation.'
    except Exception as exc:
        row['detail']=str(exc).splitlines()[0][:200]
        tmp.unlink(missing_ok=True)
    print(name,row['status'],row['detail'],flush=True)
    return row

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    rows=list(pool.map(probe,remaining[:args.limit]))
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
print(f'Previously verified {len(previous)}; candidate files {len(remaining)}; attempted {len(rows)}; verified in current probe {sum(r["status"]=="checksum verified" for r in rows)}.')
