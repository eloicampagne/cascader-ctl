"""Export the paper's paired ablations. Write summary and seed-level CSVs."""
from pathlib import Path
import pandas as pd
import final_report as fr
from ladder_table import CLASSIF, STEPS, stats

def main():
    folder = Path(__file__).resolve().parent
    output = folder / 'results' / 'paper'
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    df = fr.load()
    ablations = []
    for (ds, model, b), g in df.groupby(['dataset','model','b']):
        assert set(g[g.split=='tune'].seed)==set(range(500,505))
        previous = None
        for i, stage in enumerate(STEPS):
            method = stage.split('+')[0]
            c = 0.0 if i < 4 else None
            nu = 0.0 if i < 5 else None
            _, ev, cfg, _ = fr.best_of(g,[method],c,nu)
            assert len(ev)==20 and set(ev.index)==set(range(20)) and ev.notna().all()
            mean,se=stats(ev,ds in CLASSIF)
            record=dict(dataset={'Syn':'Synth','CIFAR':'CIFAR-10'}.get(ds,ds),model=model,b=b,stage=stage,
                        metric='accuracy_percent' if ds in CLASSIF else 'RMSE')
            for seed,value in ev.items():
                scores.append(dict(**record,seed=seed,value=100*(1-value) if ds in CLASSIF else value))
            ablations.append(dict(**record,n=20,mean=mean,se=se,previous=STEPS[i-1] if i else '',
                p_better=fr.test_less(ev,previous) if i else None,
                p_worse=fr.test_less(previous,ev) if i else None,
                verdict=fr.verdict(ev,previous) if i else ''))
            previous=ev
    out=pd.DataFrame(ablations)
    assert len(out)==42*6
    print(out.groupby(['model','stage','verdict']).size().unstack(fill_value=0))
    out.to_csv(output/'ladder_summary.csv',index=False)
    pd.DataFrame(scores).to_csv(output/'ladder_seeds.csv',index=False)

if __name__=='__main__':
    main()
