"""Parse raw ELP lexical-decision files (ldt_raw.zip from https://osf.io/eu5ca) into one trial table.
Each file: header 'Univ,Time,Date,Subject,DOB,Education', an info line, then trials
'trial,item_serial,lexicality,accuracy,RT,item'. New sessions repeat the header block.
Usage: python3 -I parse_elp.py <raw_dir> <out.csv>"""
import os, re, sys, csv
from collections import Counter

def parse_file(path):
    rows, info, session = [], None, 0
    with open(path, encoding="latin-1", errors="replace") as f:
        lines = [l.strip() for l in f]
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("Univ,"):
            session += 1
            if i + 1 < len(lines):
                info = lines[i + 1].split(",")
            i += 2; continue
        p = l.split(",")
        if len(p) == 6 and all(re.fullmatch(r"-?\d+", x.strip()) for x in p[:5]) and info:
            rows.append(dict(univ=info[0], subject=info[3] if len(info) > 3 else "", session=session,
                             trial=int(p[0]), item_serial=int(p[1]), lex=int(p[2]), acc=int(p[3]),
                             rt=int(p[4]), item=p[5].strip()))
        i += 1
    return rows

def main(raw, out):
    files = sorted(f for f in os.listdir(raw) if f.upper().endswith(".LDT"))
    skip = {"9999.LDT", "793DATA.LDT", "Data999.LDT", "Data1000.LDT", "Data1010.LDT", "Data1016.LDT"}
    n = 0; per = Counter()
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["file", "subject_id", "univ", "subject", "session", "order",
                                           "trial", "item_serial", "lex", "acc", "rt", "item"])
        w.writeheader()
        for fn in files:
            if fn in skip:
                continue
            rows = parse_file(os.path.join(raw, fn))
            if not rows:
                continue
            sid = f"{rows[0]['univ']}_{rows[0]['subject']}_{fn}"
            for k, r in enumerate(rows):
                r.update(file=fn, subject_id=sid, order=k + 1); w.writerow(r)
            n += len(rows); per[sid] = len(rows)
    print(f"files used: {len(per)}, trials: {n}, median trials/subject: {sorted(per.values())[len(per)//2]}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
