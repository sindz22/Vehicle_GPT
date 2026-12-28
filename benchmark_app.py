"""Measure AppTest widget-to-render-tree latency; excludes the browser and network."""
import json, math, statistics,time
from pathlib import Path
from streamlit.testing.v1 import AppTest

root=Path(__file__).resolve().parent
start=time.perf_counter(); app=AppTest.from_file(str(root/'app.py'),default_timeout=180).run(); setup=time.perf_counter()-start
assert not app.exception
logs=[]
for q in ['Summarize TripB38','Predict its battery temperature at 120 seconds','Compare it with TripA01','Show its events','Show events for TripA05','Unlock the car']:
    start=time.perf_counter();app.chat_input[0].set_value(q).run();elapsed=time.perf_counter()-start
    assert not app.exception
    logs.append(dict(question=q,seconds=elapsed,status=app.session_state['vg_messages'][-1]['reply'].status))
times=sorted(r['seconds'] for r in logs)
out=dict(summary=dict(setup_seconds=setup,requests=len(logs),median=statistics.median(times),maximum=max(times),over_two_seconds=sum(t>2 for t in times),scope='Streamlit AppTest server-side rerun and element construction; no real browser rendering'),queries=logs)
(root/'validation/runs/completion/app_latency.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['summary'],indent=2))
