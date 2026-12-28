"""UI regression using Streamlit AppTest, including independent sessions."""
from streamlit.testing.v1 import AppTest


def send(app, msg):
    app.chat_input[0].set_value(msg).run()
    assert not app.exception, app.exception
    return app.session_state['vg_messages'][-1]['reply']

def box(app, label):
    return next(s for s in app.selectbox if s.label == label)


app = AppTest.from_file('app.py', default_timeout=90).run()
assert not app.exception, app.exception
assert not app.session_state['vg_context'].trips
assert box(app, 'Trip to chart').value == 'TripB38'
r = send(app,'Summarize TripB38')
assert '18.90 km' in r.text
r = send(app,'Predict its battery temperature at 120 seconds')
assert r.forecast['target']==150 and '0.531 °C' in r.text
assert any('Predicted temperature' in m.label for m in app.metric)
r = send(app,'Compare it with TripA01')
assert r.trips == ('TripB38','TripA01')
r = send(app,'Show its events')
assert r.status == 'clarify'
r = send(app,'Show events for TripA05')
assert 'Simulated voltage dropout' in r.text and box(app, 'Trip to chart').value == 'TripA05'
assert send(app,'Unlock the car').status == 'refused'
# Test switching vehicle selector
box(app, 'Vehicle').set_value('cupra_born').run()
assert not app.exception, app.exception
assert box(app, 'Trip to chart').value.startswith('CUP')
box(app, 'Vehicle').set_value('bmw_i3').run()
assert not app.exception, app.exception
other = AppTest.from_file('app.py', default_timeout=90).run()
assert send(other,'How far did it go?').status == 'clarify'
assert app.session_state['vg_context'].trips == ('TripA05',)
next(b for b in app.button if b.label == 'New chat').click().run()
assert not app.session_state['vg_messages'] and not app.session_state['vg_context'].trips
assert send(app,'How far did it go?').status == 'clarify'
print('App checks passed: follow-ups, ambiguity, graph sync, refusals, reset and session isolation.')
