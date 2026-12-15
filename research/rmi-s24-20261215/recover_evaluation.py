"""Resume a stuck structural assessment with the existing 20 s per-formula timeout enforced."""
from pathlib import Path
import multiprocessing as mp
import time
import sys
import evaluate24 as original
from run24 import H,S,LOCK,prepared,read,sha,verify,save

def service(pipe):
    sys.path.insert(0,str(S))
    from score import assess
    pipe.send('READY')
    while True:
        try: message=pipe.recv()
        except EOFError: return
        if message is None:return
        ref,expr=message
        pipe.send(assess(ref,expr))

class Deadline:
    def __init__(self):
        self.process=None
        self.timeouts=0

    def __call__(self,ref,expr):
        if self.process is None:
            self.pipe,child=mp.Pipe()
            self.process=mp.Process(target=service,args=(child,))
            self.process.start()
            child.close()
            if not self.pipe.poll(40) or self.pipe.recv()!='READY':
                self.stop()
                raise RuntimeError('Assessor process did not start')
        self.pipe.send((ref,expr))
        if self.pipe.poll(20):
            return self.pipe.recv()
        self.timeouts+=1
        self.stop()
        return 'UNKNOWN',False,'TIMEOUT'

    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.join(5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
            self.pipe.close()
            self.process=None

def main():
    contract=prepared();lock=read(H/'FULL_FROZEN.json')
    assert lock['contract']==sha(LOCK) and lock['terminals'].keys()==contract['jobs'].keys()
    for q,h in lock['terminals'].items():
        root=H/'runs'/q
        assert sha(root/'DONE.json')==h
        verify(root,read(root/'DONE.json')['outputs'])
    sys.path.insert(0,str(S))
    import score
    guard=Deadline()
    score.assess=guard
    origin=original.E
    original.E=H/'evaluation_recovered'
    original.E.mkdir(exist_ok=True)
    rows=[];receipts={}
    try:
        for q,h in sorted(lock['terminals'].items()):
            path=origin/(q+'.json')
            if path.exists():
                rows.append(read(path))
            else:
                rows.append(original.evaluate(q,contract['jobs'][q],h))
                path=original.E/(q+'.json')
            assert rows[-1]['terminal']==h
            receipts[q]=dict(path=path.relative_to(H).as_posix(),sha256=sha(path))
    finally:
        guard.stop()
    save(H/'EVALUATION_RECEIPT.json',dict(assessment_freeze=sha(H/'FULL_FROZEN.json'),
              evaluator=sha(H/'evaluate24.py'),recovery=sha(Path(__file__)),hard_timeouts=guard.timeouts,rows=receipts))
    save(H/'RESULTS_VALIDATED.json',original.summarize(rows))
    print('completed',len(rows),'timeouts',guard.timeouts,flush=True)

if __name__=='__main__':main()
