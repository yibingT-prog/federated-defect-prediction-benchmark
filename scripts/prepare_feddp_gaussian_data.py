"""Rebuild all seven frozen input directories without redistributing raw data."""
import argparse,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/privacy/feddp-gaussian-extension-20261124'
URL='https://raw.githubusercontent.com/MeeteshNevendra/FedCPDP/ab5af637a60aed4c34a5338709b3ac65b344ec37/Dataset.zip'
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--archive',type=Path);g.add_argument('--download',action='store_true');a=p.parse_args()
    if a.download:
        with urllib.request.urlopen(URL,timeout=60) as r:payload=r.read()
    else:payload=a.archive.read_bytes()
    folders=[EXP/'reference']+sorted((EXP/'conditions').iterdir());verified={}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for folder in folders:
            manifest=json.loads((folder/'data_manifest.json').read_text(encoding='utf-8'))
            for name,item in manifest.items():
                matches=[s for s in z.namelist() if Path(s).name==name+'.csv'];assert len(matches)==1,name
                data=z.read(matches[0]);assert hashlib.sha256(data).hexdigest()==item['sha256'],name
                verified[(folder,name)]=data
    for (folder,name),data in verified.items():
        (folder/'data').mkdir(exist_ok=True);(folder/'data'/f'{name}.csv').write_bytes(data)
    print('PASS: all frozen CSV hashes matched;',len(verified),'files restored; no training started')
if __name__=='__main__':main()
