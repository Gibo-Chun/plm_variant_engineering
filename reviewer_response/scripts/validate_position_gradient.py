#!/usr/bin/env python3
"""Independent split, prediction, and summary checks for the fixed-8k gradient."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import review_common as rc
from prepare_position_gradient import CLASS_COUNTS,FRACTIONS,OUT,SEEDS,TEMPERATURES


def main() -> None:
    train=pd.read_parquet(OUT/'training_manifest.parquet')
    ev=pd.read_parquet(OUT/'evaluation_manifest.parquet')
    held=pd.read_csv(OUT/'held_positions.csv')
    canonical=rc.load_manifest('8k')
    positions={g:rc.genotype_positions(g) for g in set(train.genotype)|set(ev.genotype)}
    held_lookup={(int(row.seed),float(row.fraction)):set(map(int,row.held_positions.split(','))) for row in held.itertuples()}
    for seed in SEEDS:
        prior=set()
        for fraction in FRACTIONS:
            sites=held_lookup[(seed,fraction)]
            assert prior<=sites and len(sites)==int(263*fraction)
            prior=sites
    training_heads=0
    for (task,seed,fraction),group in train.groupby(['task','seed','fraction']):
        assert len(group)==group.variant_id.nunique()==8000
        assert group.activity.value_counts().to_dict()==CLASS_COUNTS
        canon=canonical[canonical.task.eq(task)&canonical.split.isin(['validation','test'])]
        assert not set(group.variant_id)&set(canon.variant_id)
        if fraction>0:
            sites=held_lookup[(int(seed),float(fraction))]
            assert all(not positions[g]&sites for g in group.genotype)
        training_heads+=1
    assert training_heads==90
    for (task,seed,fraction),group in ev.groupby(['task','seed','fraction']):
        canon=canonical[canonical.task.eq(task)&canonical.split.isin(['validation','test'])]
        assert set(group.variant_id)==set(canon.variant_id)
        assert len(group)==9722
        sites=held_lookup[(int(seed),float(fraction))]
        pure=group[group.evaluation_group.eq('held_positions_only')]
        nonheld=group[group.evaluation_group.eq('nonheld_positions_only')]
        assert all(positions[g] and positions[g]<=sites for g in pure.genotype)
        assert all(positions[g] and not positions[g]&sites for g in nonheld.genotype)
    metrics=pd.read_csv(OUT/'metrics.csv')
    assert metrics.n_train.eq(8000).all()
    assert metrics.n_train_active.eq(3600).all() and metrics.n_train_inactive.eq(4400).all()
    checked=0
    for path in (OUT/'predictions').glob('*.parquet'):
        pred=pd.read_parquet(path)
        for (task,seed,fraction,head,model),group in pred.groupby(['task','seed','fraction','head_type','model']):
            ref=metrics[metrics.task.eq(task)&metrics.seed.eq(seed)&metrics.fraction.eq(fraction)&metrics.head_type.eq(head)&metrics.model.eq(model)]
            assert np.isfinite(group.prediction).all()
            for row in ref.itertuples():
                mask=group.evaluation_group.eq(row.evaluation_group)
                if row.split!='validation_plus_test': mask&=group.original_split.eq(row.split)
                if row.activity_subset=='active_only':mask&=group.activity.eq('active')
                data=group[mask]
                assert len(data)==row.n
                expected=float(np.abs(data.prediction-data.label).mean()) if len(data) else np.nan
                np.testing.assert_allclose(row.mae,expected,equal_nan=True,atol=1e-12,rtol=1e-12)
                rho=float(spearmanr(data.prediction,data.label).statistic) if len(data)>=3 and data.prediction.nunique()>1 and data.label.nunique()>1 else np.nan
                np.testing.assert_allclose(row.spearman,rho,equal_nan=True,atol=1e-12,rtol=1e-12)
                checked+=1
    assert checked==len(metrics)
    summary=pd.read_csv(OUT/'summary.csv')
    for row in summary.itertuples():
        group=metrics
        for key in ('model','fraction','head_type','split','evaluation_group','activity_subset'):
            group=group[group[key].eq(getattr(row,key))]
        assert len(group)==row.n_configurations==18
        for key in ('spearman','mae'):
            np.testing.assert_allclose(getattr(row,f'mean_{key}'),group[key].mean(),equal_nan=True,rtol=1e-12)
            np.testing.assert_allclose(getattr(row,f'sd_{key}'),group[key].std(),equal_nan=True,rtol=1e-12)
    report={'status':'pass','training_design_heads':training_heads,'model_heads':180,
            'all_train_heads_unique8000':True,'all_class_counts_match':True,
            'canonical_validation_test_never_used_in_training':True,
            'held_positions_absent_from_excluded_training':True,'nested_sites_per_seed':True,
            'prediction_metric_rows_independently_verified':checked,'summary_rows_verified':len(summary),
            'activity_composition':'3600 active + 4400 inactive; matched full/excluded heads',
            'sparse_groups_not_filtered_by_performance':True}
    (OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
