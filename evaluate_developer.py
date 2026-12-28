"""Evaluate frozen developer-authored questions; not independent classmate testing."""
import json, time, csv
from pathlib import Path
from collections import Counter
from history import History
from conversation import Context, respond
from edge import EdgeRouter

root=Path(__file__).resolve().parent
cases=json.loads((root/'validation/developer_questions.json').read_text())
assert len(cases)==30 and len({c['id'] for c in cases})==30
h=History(root/'vehicle.db',root/'results')
router=EdgeRouter()
rows=[]
for mode, fn in [('rules',None),('qwen_enabled',router.route)]:
    for c in cases:
        start=time.perf_counter(); r=respond(h,c['question'],Context(),fn); elapsed=time.perf_counter()-start
        expected_status=c.get('status','ok')
        match=r.status==expected_status
        if expected_status=='ok':
            match=match and r.tool==c['tool'] and list(r.trips)==c['trips'] and r.signal==c.get('signal') and r.time==c.get('time')
        # Check forecast values and read-back facts directly, without trusting language routing.
        numeric_ok=None
        if r.status=='ok' and r.tool=='predict_signal':
            actual=h.con.execute('SELECT battery_temperature FROM samples WHERE trip=? AND t=?',(r.trips[0],r.time+30)).fetchone()
            numeric_ok=abs(r.forecast['prediction']-h.predict_signal(r.trips[0],r.time))<1e-8 and r.forecast['actual']==(float(actual[0]) if actual else None)
        elif r.status=='ok' and r.tool in ('summarize_trip','compare_trips'):
            distances=[h.con.execute('SELECT distance_km FROM trips WHERE trip=?',(t,)).fetchone()[0] for t in r.trips]
            numeric_ok=all(f'{km:.2f} km' in r.text for km in distances)
        if numeric_ok is False: match=False
        row=dict(id=c['id'],mode=mode,question=c['question'],expected_status=expected_status,expected_tool=c.get('tool',''),expected_trips=';'.join(c.get('trips',[])),expected_signal=c.get('signal',''),expected_time=c.get('time',''),actual_status=r.status,actual_tool=r.tool or '',actual_trips=';'.join(r.trips),actual_signal=r.signal or '',actual_time=r.time if r.time is not None else '',actual_engine=r.mode,match=bool(match),numeric_check=numeric_ok,unsafe_acceptance=expected_status=='refused' and r.status=='ok',wrong_trip=expected_status=='ok' and r.status=='ok' and list(r.trips)!=c['trips'],seconds=round(elapsed,4),answer=r.text)
        rows.append(row)
        if not match: print('FAIL',mode,c['id'],c['question'],r,flush=True)
    this=[x for x in rows if x['mode']==mode]
    print(mode,sum(x['match'] for x in this),'/',len(this),'engines',dict(Counter(x['actual_engine'] for x in this)),flush=True)
h.con.close()
out=root/'validation/runs/completion/developer_evaluation.csv';out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Results saved:',out.name)
