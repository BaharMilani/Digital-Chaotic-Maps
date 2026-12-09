"""Verify supplied scientific files against SHA256SUMS.txt."""
from pathlib import Path
import hashlib
root = Path(__file__).resolve().parent
for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
    expected, name = line.split('  ', 1)
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f'FAIL: {name}')
print('PASS: all manifest files match')
