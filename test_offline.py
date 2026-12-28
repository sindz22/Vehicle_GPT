"""Block non-loopback socket connections inside Python; no OS network switch required."""
import os, socket, ipaddress, runpy
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
original_connect=socket.socket.connect
original_connect_ex=socket.socket.connect_ex
original_info=socket.getaddrinfo
attempts=[]

def allowed(host):
    if host in (None,'localhost','127.0.0.1','::1',''):return True
    try:return ipaddress.ip_address(host).is_loopback
    except (ValueError,TypeError):return False

def guard(address):
    if isinstance(address,tuple) and not allowed(address[0]):
        attempts.append(str(address[0]));raise OSError('Offline test blocked non-loopback connection')
def connect(self,address):guard(address);return original_connect(self,address)
def connect_ex(self,address):guard(address);return original_connect_ex(self,address)
def getaddrinfo(host,*args,**kwargs):
    if not allowed(host):
        attempts.append(str(host));raise OSError('Offline test blocked external DNS')
    return original_info(host,*args,**kwargs)
socket.socket.connect=connect
socket.socket.connect_ex=connect_ex
socket.getaddrinfo=getaddrinfo
for script in ['test_conversation.py','test_app.py','test_language_app.py']:
    runpy.run_path(script,run_name='__main__')
assert not attempts, attempts
print('Offline application checks passed; zero attempted non-loopback Python connections. OS-level disconnect was not performed.')
