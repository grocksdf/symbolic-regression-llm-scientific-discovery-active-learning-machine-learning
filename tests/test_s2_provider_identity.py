import hashlib,json
from scripts import provider_transport_preflight as preflight


def test_preflight_binds_file_without_real_api(tmp_path,monkeypatch):
    env=tmp_path/'fixture.env';env.write_text('OPENAI_API_KEY=synthetic-fixture\n')
    class Response:
        status=200;headers={'Content-Type':'application/json'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,size):return json.dumps({'choices':[{'message':{'content':'{"ok":true}'}}]}).encode()
    monkeypatch.setattr(preflight,'urlopen',lambda *a,**k:Response())
    output=tmp_path/'gate.json'
    code=preflight.main(['--base-url','https://example.invalid','--model','fixture','--provider-env',str(env),'--output',str(output)])
    result=json.loads(output.read_text())
    assert code==0 and result['credential_file_unchanged']
    assert result['provider_env_sha256']==hashlib.sha256(env.read_bytes()).hexdigest()
    assert 'synthetic-fixture' not in output.read_text()
