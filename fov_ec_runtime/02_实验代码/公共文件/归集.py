"""Map the frozen experiments to publication labels for Proposed; leave all frozen sources intact."""
from pathlib import Path
import csv,shutil,hashlib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 项目路径 import P, RUN, OLD, REPORT
RESULT=RUN/'结果'
CURRENT=REPORT
DATA=P/'结果'
SOURCE=DATA/'源表'
NAME='猪精子论文_正文图表.docx'
PAPER_SOURCES=(OLD/'结果/主表/T1_population.csv',OLD/'结果/主表/T2_offline.csv',
               CURRENT/'模型结果.csv')
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def single(rows,**select):
    entries=[r for r in rows if all(r[k]==v for k,v in select.items())]
    assert len(entries)==1,(select,len(entries))
    return entries[0]
SEQUENTIAL={'sensitivity'}
def sequential_rows(path):
    rows=read(path)
    key_columns=set(rows[0]) & {'variant','model','from_model','to_model'}
    assert key_columns, path
    return [row for row in rows if all(row[k] in SEQUENTIAL for k in key_columns)]

def export_sources():
    SOURCE.mkdir(parents=True,exist_ok=True)
    for f in PAPER_SOURCES:
        if f.parent==CURRENT:
            write(SOURCE/f.name,sequential_rows(f))
            continue
        shutil.copyfile(f,SOURCE/f.name)
        assert digest(f)==digest(SOURCE/f.name)

def order_robustness():
    import pandas as pd
    raw=pd.read_csv(CURRENT/'逐顺序.csv.gz',float_precision='round_trip')
    prop=raw[raw.variant=='sensitivity']
    rows=[]
    for cohort in ('main','valid','short'):
        for group,expected_n in (('original',1),('random192',192),('stress64',64)):
            sub=prop[(prop.cohort==cohort)&(prop.group==group)]
            assert len(sub)==expected_n,(cohort,group,len(sub))
            for metric in ('AP','F1','FP','FN'):
                vals=sub[metric].astype(float)
                rows.append(dict(Method='Proposed',Source='sensitivity',group=group,cohort=cohort,
                                 metric=metric,n=len(vals),mean=float(vals.mean()),
                                 sd=float(vals.std(ddof=1)) if len(vals)>1 else 0.0,
                                 min=float(vals.min()),max=float(vals.max())))
    return pd.DataFrame(rows)

def export_order_robustness():
    df=order_robustness()
    df.to_csv(DATA/'S5_主模型顺序稳健性.csv',index=False,encoding='utf-8-sig',float_format='%.15g')
    return df

def base():
    export_sources()
    from 实验一_离线早判.代码.table2 import build as offline_table
    offline_table()
    from 实验三_外部算法对照.代码.table3 import build as external_table
    external_table()
    df=export_order_robustness()
    print(f'已导出 {len(PAPER_SOURCES)} 份源表与 S5_主模型顺序稳健性.csv（{len(df)} 行）。')
if __name__=='__main__':base()

