#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c inputs.sha256
here=$PWD
dir=$(mktemp -d)
echo "Scratch output: $dir"
cd "$dir"
cp -r "$here"/{v8,hand,tex} .
mkdir raw
tar xf v8/evidence/COMS4776_ALL_OVERNIGHT.tar.gz -C raw
tar xf v8/code/dec14/operator_study/runs.tar.gz
tar xf v8/code/dec14/backup_audit/trajectories.tar.gz
cp "$here"/{check,extra,visuals}.py .
tar xf hand/reproduction/COMS4776_Round3_results.tar.gz -C hand/reproduction
python check.py >check.log
python v8/code/study/v8/analyze.py --archive v8/evidence/COMS4776_ALL_OVERNIGHT.tar.gz --out earlier >earlier.log
python - <<'PY'
import pandas as pd
d=pd.read_csv('endpoints.csv').rename(columns={'t':'frame'})
d["ntrain"]=d.ntrain.astype(int)
f='tex/figure_seed_data.csv'
cols=pd.read_csv(f).columns
d[d.batch.isin(['frames','switch','mechanism','mixers'])].sort_values(['batch','p','frame','seed','arm','model','lr','wd','reset'])[cols].to_csv(f,index=False)
v=d.query('batch=="f121"').groupby(['frame','ntrain','arm']).test.quantile([.5,.1,.9]).unstack()
v=v[[.5,.1,.9]]
v.columns=['median','q10','q90']
v.index.names=['shear','train_n','arm']
v.to_csv('tex/f121_summary.csv')
PY
python tex/build_figures.py
python extra.py >dynamics.log
python visuals.py >visuals.log
cd hand/reproduction
export OMP_NUM_THREADS=1
python audit.py --root coms4776-round3 --archive COMS4776_Round3_results.tar.gz >"$dir/audit.log"
python replay_checkpoints.py --root coms4776-round3 >"$dir/replay.log"
mkdir analysis_only
for b in mechanism switch frames dim3 f121 mixers; do
 ln -s "$PWD/coms4776-round3/$b" "analysis_only/$b"
done
python source/analyze.py --root analysis_only
python - <<'PY'
import json,pathlib
for name in ('endpoints.json','contrasts.json'):
 x,y=[json.loads((pathlib.Path(base)/name).read_text()) for base in ('analysis_only','coms4776-round3')]
 assert x==y,name
 print('Exact reconstruction',name,len(x))
PY
echo "Done. Rebuilt outputs in $dir"
