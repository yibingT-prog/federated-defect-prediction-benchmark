import json,os,subprocess,sys,time
from pathlib import Path
import torch
R=Path(__file__).resolve().parent
def save(v):
    p=R/'study_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def run(folder,*args):
    subprocess.run([sys.executable,'-u',*args],cwd=folder,check=True)
def compare(left,right):
    a=torch.load(left/'final_model.pt',weights_only=True,map_location='cpu');b=torch.load(right/'final_model.pt',weights_only=True,map_location='cpu')
    assert all(torch.equal(a[k],b[k]) for k in a)
    for name in ['predictions.csv','validation_predictions.csv']:
        assert (left/name).read_bytes()==(right/name).read_bytes(),name
def main():
    lock=R/'study.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        run(R,'test_privacy.py');cs=json.loads((R/'study.json').read_text())['conditions']
        for c in cs:
            run(R/'conditions'/c,'verify.py','--preflight')
        for target in ['ar5','CM1']:
            save(dict(stage='reference',target=target,time=time.time()))
            run(R/'reference','train.py','--target',target,'--seed','0','--out','pilot')
            for c in cs:
                folder=R/'conditions'/c;save(dict(stage='pilot',condition=c,target=target,time=time.time()))
                run(folder,'train.py','--target',target,'--seed','0','--out','pilot')
                run(folder,'verify_models.py','--out','pilot')
            compare(R/'reference/pilot'/target/'0',R/'conditions/none/pilot'/target/'0')
        # Stateless noise and restored training RNG must reproduce uninterrupted training.
        folder=R/'conditions/sigma_0p1';save(dict(stage='resume_check',time=time.time()))
        run(folder,'train.py','--target','ar5','--seed','0','--out','resume_check','--stop-after','3')
        run(folder,'train.py','--target','ar5','--seed','0','--out','resume_check')
        compare(folder/'pilot/ar5/0',folder/'resume_check/ar5/0')
        (R/'pilot_gate.json').write_text(json.dumps(dict(ok=True,full_round_pilot_runs=12,baseline_exact=True,resume_exact=True)))
        for c in cs:
            save(dict(stage='formal',condition=c,time=time.time(),expected=1380))
            folder=R/'conditions'/c
            run(folder,'schedule.py','--workers','2')
            run(folder,'verify_models.py')
            assert json.loads((folder/'model_verification_runs.json').read_text())['checked']==230
        save(dict(stage='completed_verified',expected=1380,time=time.time()))
    except BaseException as e:
        save(dict(stage='failed',error=str(e),time=time.time()));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
