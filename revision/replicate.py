"""Fresh diagnostic, independent of archived response logs. No case text exported."""
from narrative import *
from format_audit import classify
from llama_cpp import Llama
import os,time
folder=Path(os.environ['CACHE'])
weights=sorted(Path(os.environ['MODELS']).glob('*7b*gguf'))
assert len(weights)==2
for path,h in zip(weights,HASHES['7B']):
 with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
rows=evidence(folder)
llm=Llama(model_path=str(weights[0]),n_ctx=512,n_threads=6,n_threads_batch=6,n_gpu_layers=0,seed=3,verbose=False)
out=[]
for i,row in enumerate(rows):
 for repair in ([False,True] if i<6 else [False]):
    t=time.time()
    s=generate(llm,row,repair)
    kind=classify(s,row)
    parts=s.strip().split('|')
    out.append(dict(example=int(repair),status=kind,fields=len(parts),fence=int('```' in s),newline=int('\n' in s.strip()),comma=int(',' in s),equals=int('=' in s),letters=int(any(c.isalpha() for c in s.replace('NA','')))))
    print(i,out[-1],round(time.time()-t,1),flush=True)
    pd.DataFrame(out).groupby(list(out[0])).size().reset_index(name='n').to_csv('revision/replication.csv',index=False)
