"""Compare two submission zips member by member (ignores zip timestamps).

    python3 -I scratch/compare_zips.py a.zip b.zip
"""
import sys
import zipfile

a, b = (zipfile.ZipFile(p) for p in sys.argv[1:3])
na, nb = sorted(a.namelist()), sorted(b.namelist())
if na != nb:
    raise SystemExit(f"different member lists: {len(na)} vs {len(nb)}")
diff = [n for n in na if a.read(n) != b.read(n)]
print(f"{len(na)} members, {len(diff)} differ")
for n in diff[:10]:
    print("  differs:", n)
sys.exit(1 if diff else 0)
