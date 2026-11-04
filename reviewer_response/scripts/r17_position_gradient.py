#!/usr/bin/env python3
"""Fit fixed-8k Vmax position-held-out gradients from prepared manifests.

Uses frozen SaProt/ESMC full-universe embeddings. Every head has the same
8,000 unique rows and activity composition. Models are selected using only
five-fold training CV over the publication alpha grid; canonical evaluation
labels never enter scaling, fitting, or hyperparameter selection.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import hashlib
import json
import multiprocessing as mp
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import review_common as rc
from prepare_position_gradient import BUDGET, CLASS_COUNTS, FRACTIONS, OUT, SEEDS, TEMPERATURES

MODEL_CACHES = {"saprot_650m": rc.EMB_16K_SAPROT, "esmc_600m": rc.EMB_16K_ESMC}
ALPHAS = np.logspace(-3, 4, 15)


def score(labels, predictions) -> dict:
    y, p = np.asarray(labels, float), np.asarray(predictions, float)
    n = len(y)
    mae = float(np.abs(y-p).mean()) if n else np.nan
    rho = np.nan
    r2 = np.nan
    if n >= 3 and np.unique(y).size > 1 and np.unique(p).size > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConstantInputWarning)
            rho = float(spearmanr(y, p).statistic)
            r = float(pearsonr(y, p).statistic)
            r2 = float(r * r)
    return {"n": n, "spearman": rho, "r2": r2, "mae": mae,
            "rmse": float(np.sqrt(np.square(y-p).mean())) if n else np.nan,
            "sparse_group": bool(n<30)}


def materialize_cache(slug: str, ids: list[str], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    npy, names = outdir/f'{slug}.npy', outdir/f'{slug}_ids.npy'
    if npy.exists() and names.exists():
        previous = np.load(names, allow_pickle=False).tolist()
        if previous == ids:
            print(f"Embedding cache current: {slug}",flush=True)
            return
        raise ValueError(f"Existing cache IDs differ for {slug}")
    base = np.load(MODEL_CACHES[slug],allow_pickle=True)
    base_ids = base['genotypes'].tolist()
    base_map = {value:index for index,value in enumerate(base_ids)}
    extra = np.load(rc.TABLES.parent/'embeddings'/f'embeddings_{slug}_universe_missing.npz',allow_pickle=False)
    extra_map = {value:index for index,value in enumerate(extra['genotypes'].tolist())}
    base_x, extra_x = base['embeddings'], extra['embeddings']
    if set(base_map)&set(extra_map):
        raise ValueError('Base and missing cache IDs overlap')
    matrix = np.empty((len(ids),base_x.shape[1]),dtype=np.float32)
    for i, value in enumerate(ids):
        if value in base_map: matrix[i]=base_x[base_map[value]]
        elif value in extra_map: matrix[i]=extra_x[extra_map[value]]
        else: raise KeyError(f'{slug} missing {value}')
    if not np.isfinite(matrix).all(): raise ValueError('Nonfinite embedding')
    np.save(npy,matrix)
    np.save(names,np.asarray(ids,dtype='U20'))
    print(f"Prepared {slug} matrix {matrix.shape}",flush=True)


def run_configuration(out: str, temp: int, seed: int, slug: str) -> str:
    root=Path(out)
    task=f'TEM1_temp_{temp}_log10Vmax_median'
    saved=root/'predictions'/f'{task}_{seed}_{slug}.parquet'
    metrics_path=root/'per_configuration'/f'{task}_{seed}_{slug}.csv'
    if saved.exists() and metrics_path.exists():
        return f'Cached {task} seed={seed} {slug}'
    started=time.time()
    train=pd.read_parquet(root/'training_manifest.parquet')
    train=train[train.task.eq(task)&train.seed.eq(seed)].copy()
    evaluation=pd.read_parquet(root/'evaluation_manifest.parquet')
    evaluation=evaluation[evaluation.task.eq(task)&evaluation.seed.eq(seed)].copy()
    names=np.load(root/'feature_cache'/f'{slug}_ids.npy',allow_pickle=False).tolist()
    index={v:i for i,v in enumerate(names)}
    x=np.load(root/'feature_cache'/f'{slug}.npy',mmap_mode='r')
    eval_unique=evaluation.drop_duplicates('variant_id')
    y_eval=eval_unique.label.to_numpy(float)
    x_eval=x[[index[v] for v in eval_unique.variant_id]]
    prediction_lookup={}
    alpha_lookup={}
    for fraction in (0.0,*FRACTIONS):
        chosen=train[train.fraction.eq(fraction)]
        if len(chosen)!=8000 or chosen.variant_id.nunique()!=8000:
            raise ValueError('Training head not fixed at 8000 unique variants')
        if chosen.activity.value_counts().to_dict()!=CLASS_COUNTS:
            raise ValueError('Training composition mismatch')
        features=x[[index[v] for v in chosen.variant_id]].astype(np.float64)
        labels=chosen.label.to_numpy(dtype=np.float64)
        model=make_pipeline(StandardScaler(),RidgeCV(alphas=ALPHAS,cv=5,scoring='neg_root_mean_squared_error'))
        with threadpool_limits(limits=4):
            model.fit(features,labels)
            predictions=model.predict(x_eval)
        prediction_lookup[fraction]=dict(zip(eval_unique.variant_id,predictions))
        alpha_lookup[fraction]=float(model[-1].alpha_)
        head_name='full_8k' if fraction==0 else f'position_excluded_{int(fraction*100)}pct_8k'
        joblib.dump(model,root/'heads'/f'{task}_{seed}_{slug}_{head_name}.joblib',compress=3)
    results=[]
    pred_rows=[]
    for fraction in FRACTIONS:
        ev=evaluation[evaluation.fraction.eq(fraction)].copy()
        for head_type, key in (('full_8k',0.0),('position_excluded_8k',fraction)):
            ev['prediction']=ev.variant_id.map(prediction_lookup[key])
            if ev.prediction.isna().any(): raise ValueError('Missing evaluation prediction')
            view=ev.copy()
            view['head_type']=head_type
            view['model']=rc.MODEL_DISPLAY[slug]
            view['n_train']=8000
            view['n_train_active']=3600
            view['n_train_inactive']=4400
            pred_rows.append(view)
            for split in ('validation_plus_test','validation','test'):
                sub=ev if split=='validation_plus_test' else ev[ev.original_split.eq(split)]
                for category in ('held_positions_only','nonheld_positions_only','mixed_positions'):
                    group=sub[sub.evaluation_group.eq(category)]
                    for activity_subset in ('all','active_only'):
                        selected=group if activity_subset=='all' else group[group.activity.eq('active')]
                        s=score(selected.label,selected.prediction)
                        results.append({'task':task,'temperature':temp,'seed':seed,'fraction':fraction,
                                        'model':rc.MODEL_DISPLAY[slug],'head_type':head_type,
                                        'split':split,'evaluation_group':category,'activity_subset':activity_subset,
                                        'n_train':8000,'n_train_active':3600,'n_train_inactive':4400,
                                        'best_alpha':alpha_lookup[key],**s})
    pd.concat(pred_rows,ignore_index=True).to_parquet(saved,index=False)
    pd.DataFrame(results).to_csv(metrics_path,index=False)
    return f'Done {task} seed={seed} {slug} {time.time()-started:.1f}s'


def summarize(out: Path) -> None:
    rows=[pd.read_csv(path) for path in sorted((out/'per_configuration').glob('*.csv'))]
    if len(rows)!=36:
        raise ValueError(f'Expected 36 task/seed/model records, found {len(rows)}')
    combined=pd.concat(rows,ignore_index=True)
    combined.to_csv(out/'metrics.csv',index=False)
    summary=(combined.groupby(['model','fraction','head_type','split','evaluation_group','activity_subset'],as_index=False)
             .agg(n_configurations=('task','count'),n_temperatures=('temperature','nunique'),
                  n_seeds=('seed','nunique'),n_valid_spearman=('spearman','count'),
                  mean_spearman=('spearman','mean'),sd_spearman=('spearman','std'),
                  n_valid_r2=('r2','count'),mean_r2=('r2','mean'),sd_r2=('r2','std'),
                  mean_mae=('mae','mean'),sd_mae=('mae','std'),
                  mean_eval_n=('n','mean'),min_eval_n=('n','min'),max_eval_n=('n','max'),
                  n_sparse_groups=('sparse_group','sum'),min_train_n=('n_train','min'),max_train_n=('n_train','max')))
    if not summary.n_configurations.eq(18).all() or not summary.min_train_n.eq(8000).all():
        raise ValueError('Summary denominator or fixed training budget failed')
    summary.to_csv(out/'summary.csv',index=False)
    main=summary[summary.split.eq('validation_plus_test')&summary.evaluation_group.eq('held_positions_only')&summary.activity_subset.eq('all')]
    main.to_csv(out/'primary_summary.csv',index=False)
    print(main[['model','fraction','head_type','mean_spearman','sd_spearman','mean_r2','sd_r2','mean_mae','sd_mae','min_eval_n','max_eval_n','n_valid_spearman']].round(4).to_string(index=False))


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    for folder in ('heads','predictions','per_configuration','feature_cache'):
        (args.output_dir/folder).mkdir(parents=True,exist_ok=True)
    if not args.summary_only:
        train=pd.read_parquet(args.output_dir/'training_manifest.parquet')
        ev=pd.read_parquet(args.output_dir/'evaluation_manifest.parquet')
        ids=sorted(set(train.variant_id)|set(ev.variant_id))
        for slug in MODEL_CACHES:
            materialize_cache(slug,ids,args.output_dir/'feature_cache')
        jobs=[(str(args.output_dir),t,s,slug) for t in TEMPERATURES for s in SEEDS for slug in MODEL_CACHES]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as executor:
            futures=[executor.submit(run_configuration,*job) for job in jobs]
            for completed in as_completed(futures):
                print(completed.result(),flush=True)
    summarize(args.output_dir)


if __name__=='__main__':
    main()
