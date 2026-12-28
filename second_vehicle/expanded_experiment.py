"""Separate exploratory TUM Taycan power study, preserving the original two-trip run.
Use SHA-512-verified raw files plus the original verified and processed cache if a
raw download is unavailable. Signal ranges and units follow the earlier study's
assumptions; the source dictionary and sign convention still require confirmation.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
from acquire import base,cols
p=argparse.ArgumentParser();p.add_argument('raw_directory',type=Path,nargs='?');p.add_argument('--processed',type=Path,help='Reproduce from included processed samples');p.add_argument('--output',type=Path,default=base/'expanded');args=p.parse_args(); out=args.output;out.mkdir(parents=True,exist_ok=True)
if (args.raw_directory is None) == (args.processed is None):
    p.error('Supply exactly one raw_directory or --processed')
cache=pd.read_parquet(args.processed or base/'seconds.parquet'); prepared={name:d.drop(columns='trip') for name,d in cache.groupby('trip')}; audit=[]
if args.processed:
    audit=[dict(trip=tid,source='included processed cache',status='eligible candidate') for tid in prepared]
for line in ([] if args.processed else (base/'checksum.sha512').read_text().splitlines()):
    digest,n=line.split();name=n.split(chr(92))[-1];tid=Path(name).stem;src=args.raw_directory/name
    if not src.exists():
        if tid in prepared:audit.append(dict(trip=tid,source='original verified processed cache',status='eligible candidate'))
        else:audit.append(dict(trip=tid,source='raw unavailable',status='excluded'))
        continue
    if hashlib.sha512(src.read_bytes()).hexdigest()!=digest: audit.append(dict(trip=tid,source='raw checksum mismatch',status='excluded'));continue
    x=pd.read_csv(src,usecols=lambda c:c in cols).reindex(columns=cols).apply(pd.to_numeric,errors='coerce').dropna(subset=['time'])
    if x.empty or not x.time.is_monotonic_increasing:audit.append(dict(trip=tid,source='verified raw',status='invalid timestamp'));continue
    x.index=pd.to_timedelta(x.pop('time'),unit='s')
    for c,(lo,hi) in zip(cols[1:],[(0,400),(100,1100),(-2000,2000),(-50,100)]):x[c]=x[c].where(x[c].between(lo,hi))
    s=x.resample('1s').mean().ffill(limit=2)
    eligible=len(s.dropna(subset=cols[1:4]))>=120
    audit.append(dict(trip=tid,source='verified raw',status='eligible candidate' if eligible else 'insufficient simultaneous power signals',seconds=len(s),complete_power_seconds=len(s.dropna(subset=cols[1:4])),temperature_seconds=int(s.temp_battery_avg.notna().sum())))
    if eligible: prepared[tid]=s
rows=[]; usable={}
for tid,d in prepared.items():
    d=d.sort_index(); assert d.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all(), tid
    power=d.hv_voltage*d.hv_current/1000;speed=d.vehicle_speed
    f=pd.DataFrame(dict(speed=speed,avg=speed.rolling(10).mean(),now=power,future=power.shift(-30))).dropna()
    if len(f)>=60: rows.append(f.assign(trip=tid));usable[tid]=d
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
if len(usable)<5:raise SystemExit(f'Only {len(usable)} usable recordings; retain the original exploratory result.')
ids=sorted(usable); data=pd.concat(rows); pd.concat([x.assign(trip=tid) for tid,x in usable.items()]).to_parquet(out/'seconds.parquet'); scores=[];splits={}; predicted=[]
for seed in [42,1,2]:
    shuffled=np.random.default_rng(seed).permutation(ids);k=max(1,round(.15*len(ids)));groups=dict(train=shuffled[2*k:].tolist(),validation=shuffled[k:2*k].tolist(),test=shuffled[:k].tolist());splits[seed]=groups
    assert len(set(sum(groups.values(),[])))==len(ids)
    train,val,test=[data[data.trip.isin(group)] for group in groups.values()]; features=['speed','avg']
    m=lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,n_jobs=2,verbosity=-1,random_state=seed);m.fit(train[features],train.future-train.now,eval_set=[(val[features],val.future-val.now)],eval_metric='rmse',callbacks=[lgb.early_stopping(30,verbose=False)]);m.booster_.save_model(str(out/f'power_{seed}.txt'))
    result=test[['trip','now','future']].copy(); result['seed']=seed
    for label,pred in [('Persistence',test.now),('Training mean',train.future.mean()),('LightGBM',test.now+m.predict(test[features]))]:
        err=test.future-pred;scores.append([seed,label,len(test),err.abs().mean(),np.sqrt((err**2).mean())]);result[label]=pred
    predicted.append(result)
(out/'splits.json').write_text(json.dumps(splits,indent=2));table=pd.DataFrame(scores,columns=['seed','model','seconds','MAE','RMSE']);table.to_csv(out/'scores.csv',index=False);pd.concat(predicted).to_csv(out/'predictions.csv'); print('Usable trips:',ids,flush=True);print(table.groupby('model')[['MAE','RMSE']].agg(['mean','std']).to_string(),flush=True)
