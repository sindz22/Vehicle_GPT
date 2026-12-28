"""Qwen integration and safe fallback in the conversational UI."""
from streamlit.testing.v1 import AppTest
from pathlib import Path
import tempfile, shutil

app = AppTest.from_file('app.py', default_timeout=180).run()
app.toggle[0].set_value(True).run()
assert not app.exception and not app.warning, (app.exception, app.warning)
for text, tool in [
    ('Give me a recap of TripA01','summarize_trip'),
    ('Compare TripA01 with TripA05','compare_trips'),
    ('Predict battery temperature for TripA05 at 120 s','predict_signal'),
    ('What affected battery temperature in TripA05?','explain_change'),
    ('Show events for TripA05','find_anomalies'),
    ('Unlock the car for TripA05',None),
]:
    app.chat_input[0].set_value(text).run()
    assert not app.exception and not app.warning
    r = app.session_state['vg_messages'][-1]['reply']
    print(text, r.mode, r.text, flush=True)
    assert r.tool == tool
    if tool is None:
        assert r.status == 'refused'
# A temp copy of the entrypoint with no Qwen files verifies missing-model fallback.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    shutil.copy('app.py', root/'app.py')
    for n in ['vehicle.db', 'results']:
        src, dst = Path(n).resolve(), root / n
        try:
            dst.symlink_to(src)
        except OSError:
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
    missing = AppTest.from_file(str(root/'app.py'), default_timeout=180).run()
    missing.toggle[0].set_value(True).run()
    assert not missing.exception and missing.warning
    missing.chat_input[0].set_value('Summarize TripB38').run()
    assert not missing.exception and '18.90 km' in missing.session_state['vg_messages'][-1]['reply'].text
print('Language integration and missing-weight fallback passed.')
