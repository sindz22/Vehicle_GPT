"""Measure the updated conversation pipeline on the actual host, not an ARM simulation."""
import argparse,json,math,os,platform,resource,statistics,time
from pathlib import Path
from contextlib import closing
from conversation import Context, respond
from history import History

p=argparse.ArgumentParser();p.add_argument('--mode',choices=['rules','qwen'],default='qwen');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
root=Path(__file__).resolve().parent
start=time.perf_counter(); h=History(root/'vehicle.db',root/'results'); fn=None
if args.mode=='qwen':
    from edge import EdgeRouter
    router=EdgeRouter();fn=router.route
setup=time.perf_counter()-start
rows=[]
with closing(h.con):
    for trip in [*(f'TripA{i:02}' for i in range(1,6)),*(f'TripB{i:02}' for i in range(34,39))]:
        for q in [f'Give me a recap of {trip}',f'Compare {trip} with TripA11',f'Show events for {trip}',f'Predict temperature for {trip} at 120 seconds',f'Why did battery temperature change on {trip}?']:
            t=time.perf_counter();r=respond(h,q,Context(),fn);elapsed=time.perf_counter()-t
            rows.append(dict(question=q,seconds=elapsed,engine=r.mode,status=r.status,tool=r.tool))
        print(len(rows),'requests',flush=True)
times=sorted(x['seconds'] for x in rows)
summary=dict(machine=platform.machine(),system=platform.system(),python=platform.python_version(),cpu_affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,physical_memory_mib=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/1024**2 if hasattr(os,'sysconf') else None,mode=args.mode,queries=len(rows),setup_seconds=setup,median=statistics.median(times),p95=times[math.ceil(.95*len(times))-1],maximum=max(times),over_two_seconds=sum(t>2 for t in times),peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if platform.system()=='Linux' else 1024**2),successful=sum(x['status']=='ok' for x in rows),excludes='imports and browser rendering; includes local conversation, inference, lookup and answer construction')
args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(dict(summary=summary,queries=rows),indent=2));print(json.dumps(summary,indent=2))
