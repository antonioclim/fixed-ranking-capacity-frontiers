"""Verify pinned public source inputs and extract into a new local directory."""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import argparse,hashlib
p=argparse.ArgumentParser();p.add_argument('--software-zip',type=Path,required=True);p.add_argument('--research-materials-zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(a.software_zip.read_bytes())=='520f2c001d47df7e028497ae933109786be77e7f62dccb9c434f4497b8179975'
assert sha(a.research_materials_zip.read_bytes())=='872f7f71fee4fc79dcfdccec9719e5579940dce7431148f6c45318731c5bbcc8'
with ZipFile(a.research_materials_zip) as z:ref=z.read('research-materials/current/H7/country_policy_results.csv')
assert sha(ref)=='e123b174a95edc2edf855f216256ef90da3fbb6f774afefc91bc2daea2d765fc'
a.out.mkdir(parents=True,exist_ok=False)
with ZipFile(a.software_zip) as z:
 for n in z.namelist():
  s=PurePosixPath(n)
  assert not s.is_absolute() and '..' not in s.parts and '\\' not in n and ':' not in n
  if n.endswith('/'):continue
  q=a.out/'software_v120'/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(z.read(n))
(a.out/'country_policy_results.csv').write_bytes(ref)
print('PASS: pinned software and historical reference extracted.')
