from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
m=json.loads((r/'MANIFEST_SHA256.json').read_text(encoding='utf-8'))
for n,h in m.items():
 p=r/n
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise SystemExit('FAIL: '+n)
print(f'PASS: {len(m)} files match the delivered manifest.')
