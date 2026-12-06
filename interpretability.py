"""PHQ-9 interpretability on the existing nested CV training folds only.
Run from the project folder: python interpretability.py --selftest
                            python interpretability.py --k 3 9
Default same mode shares the partial-sum-selected items in each fold.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from nested_cv import (load_train, macro_f1, StratifiedKFold, N_OUTER, SEED,
                       CLASS_NAMES, CART, RandomForest, plt)


def predict(model, X):
    # Identical inputs have identical predictions; compress only for speed.
    unique, inverse = np.unique(X, axis=0, return_inverse=True)
    return model.predict(unique)[inverse]


def permutation(model, X, y, w, repeats, rng):
    # Expand full patterns to individual respondents BEFORE shuffling.
    counts = np.asarray(w, dtype=int)
    if not np.array_equal(counts, w) or (counts < 1).any():
        raise ValueError('Expected positive integer respondent counts')
    Xr, yr = np.repeat(X, counts, axis=0), np.repeat(y, counts)
    wr = np.ones(len(yr))
    baseline = macro_f1(yr, predict(model, Xr), wr)
    for j in range(X.shape[1]):
        for r in range(repeats):
            shuffled = Xr.copy()
            shuffled[:, j] = rng.permutation(Xr[:, j])
            score = macro_f1(yr, predict(model, shuffled), wr)
            yield j, r, baseline, score, baseline - score


def tree_results(Xtr, ytr, wtr, Xva, yva, wva, forest, names, depths, leaf):
    teacher_tr = predict(forest, Xtr)
    teacher_va = predict(forest, Xva)
    for depth in depths:
        for kind, target in [('surrogate', teacher_tr), ('direct_CART', ytr)]:
            tree = CART(max_depth=depth, min_weight_leaf=leaf).fit(Xtr, target, wtr)
            pred = predict(tree, Xva)
            row = dict(depth=depth, model=kind, min_weight_leaf=leaf,
                       macro_f1=macro_f1(yva, pred, wva),
                       fidelity=float(np.average(pred == teacher_va, weights=wva)),
                       n_leaves=tree.n_leaves(), n_items=len(tree.items_used()),
                       items_used='-'.join(names[j] for j in tree.items_used()),
                       forest_macro_f1=macro_f1(yva, teacher_va, wva))
            rules = [dict(rule=cond, prediction=CLASS_NAMES[cls])
                     for cond, cls in tree.rules(names)]
            yield row, rules


def save_outputs(out, imp, trees, rules, baselines, ks, nfolds):
    out.mkdir(parents=True, exist_ok=True)
    imp, trees = pd.DataFrame(imp), pd.DataFrame(trees)
    imp.to_csv(out/'permutation_repeats.csv', index=False)
    trees.to_csv(out/'surrogate_folds.csv', index=False)
    pd.DataFrame(rules).to_csv(out/'tree_rules.csv', index=False)
    pd.DataFrame(baselines).to_csv(out/'forest_baselines.csv', index=False)
    fold = imp.groupby(['k','fold','question'], as_index=False).agg(
        mean_drop=('drop','mean'), shuffle_sd=('drop','std'))
    fold.to_csv(out/'importance_folds.csv', index=False)
    summary = fold.groupby(['k','question'], as_index=False).agg(
        mean_drop=('mean_drop','mean'), sd_across_folds=('mean_drop','std'),
        folds_selected=('fold','nunique'), mean_shuffle_sd=('shuffle_sd','mean'))
    # Not selected != measured zero; report missing item importances as NA.
    index = pd.MultiIndex.from_product([ks, range(1,10)], names=['k','question'])
    summary = summary.set_index(['k','question']).reindex(index).reset_index()
    summary['folds_selected'] = summary.folds_selected.fillna(0).astype(int)
    summary['folds_run'] = nfolds
    summary.to_csv(out/'importance_summary.csv', index=False)
    ts = trees.groupby(['k','depth','model'], as_index=False).agg(
        macro_f1_mean=('macro_f1','mean'), macro_f1_sd=('macro_f1','std'),
        fidelity_mean=('fidelity','mean'), fidelity_sd=('fidelity','std'),
        leaves_mean=('n_leaves','mean'), items_mean=('n_items','mean'),
        forest_macro_f1_mean=('forest_macro_f1','mean'), folds=('fold','nunique'))
    ts.to_csv(out/'surrogate_summary.csv', index=False)
    paired = trees.pivot(index=['k','fold','depth'], columns='model', values='macro_f1').reset_index()
    paired['surrogate_minus_direct'] = paired['surrogate'] - paired['direct_CART']
    paired.to_csv(out/'surrogate_paired_differences.csv', index=False)
    for k in ks:
        d = summary[(summary.k == k) & (summary.folds_selected > 0)].sort_values('mean_drop')
        fig, ax = plt.subplots(figsize=(8,4.8))
        ax.barh([f'Q{q} ({n}/{nfolds} folds)' for q,n in zip(d.question,d.folds_selected)],
                d.mean_drop, xerr=d.sd_across_folds.fillna(0), capsize=3)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_xlabel('Mean decrease in macro-F1 (error bars: fold SD)')
        ax.set_title(f'Permutation importance: k={k}')
        fig.tight_layout(); fig.savefig(out/f'importance_k{k}.png', dpi=150); plt.close(fig)
    print('\nImportance (conditional on question being selected):\n',summary.to_string(index=False))
    print('\nTree comparison:\n',ts.to_string(index=False))


def selftest():
    class Toy:
        def predict(self, X): return X[:,0]
    X = np.array([[0,0],[1,0],[2,0]])
    y = X[:,0]; w = np.array([10,20,30])
    results = list(permutation(Toy(), X, y, w, 10, np.random.default_rng(42)))
    assert len(results)==20 and all(r[2]==1 for r in results)
    assert np.mean([r[4] for r in results if r[0]==0]) > .2
    assert all(r[4]==0 for r in results if r[0]==1)
    X2 = np.array([[a,b,c] for a in range(3) for b in range(4) for c in range(4)])
    y2 = X2[:,0]; w2 = np.ones(len(y2))
    f = RandomForest(n_trees=5, max_features='all', random_state=50).fit(X2,y2,w2)
    rows = list(tree_results(X2,y2,w2,X2,y2,w2,f,['Q1','Q2','Q3'],[2,3,4],1))
    assert len(rows)==6 and all(0<=r['fidelity']<=1 and r['n_leaves']<=2**r['depth'] for r,_ in rows)
    assert all(len(rules)==r['n_leaves'] for r,rules in rows)
    print('Self-test passed: respondent-level permutation, macro-F1, fidelity, tree size and rules.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--k', type=int, nargs='+', default=[3,9], choices=range(1,10))
    ap.add_argument('--mode', choices=['same','own'], default='same')
    ap.add_argument('--nested-dir', default='nested_medium')
    ap.add_argument('--outdir', default='results/interpretability')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--depths', type=int, nargs='+', default=[2,3,4])
    ap.add_argument('--tree-leaf', type=int, default=1, help='Same minimum respondent weight for both small trees')
    ap.add_argument('--folds', type=int, nargs='+', default=list(range(N_OUTER)), choices=range(N_OUTER), help='Zero-based folds; use all five for report')
    args=ap.parse_args()
    if args.selftest: selftest(); return
    if args.repeats<1 or args.tree_leaf<1 or min(args.depths)<1: ap.error('repeats, tree-leaf and depths must be positive')
    ks, selected_folds, depths = sorted(set(args.k)), sorted(set(args.folds)), sorted(set(args.depths))
    nested=Path(args.nested_dir)
    cfg=json.loads((nested/'config.json').read_text())
    choices=pd.read_csv(nested/'nested_choices.csv')
    if cfg['seed']!=SEED: raise ValueError('Nested seed differs from current nested_cv.py')
    X,y,w=load_train()
    folds=list(StratifiedKFold(N_OUTER,shuffle=True,random_state=SEED).split(X,y))
    out=Path(args.outdir)
    imp, trees, rules, baselines=[],[],[],[]
    print(f'Training split only: {int(w.sum())} respondents, {len(y)} unique patterns; mode={args.mode}',flush=True)
    for k in ks:
        for fold in selected_folds:
            t=time.monotonic()
            tr,va=folds[fold]
            pick=choices[(choices.k==k)&(choices.fold==fold)&(choices.model=='Forest (own, tuned)')&(choices['mode']==args.mode)]
            if len(pick)!=1: raise ValueError(f'Expected exactly one saved choice for k={k}, fold={fold}')
            pick=pick.iloc[0]
            cols=[int(i)-1 for i in str(pick['items']).split('-')]
            if len(cols)!=k or len(set(cols))!=k or any(i not in range(9) for i in cols): raise ValueError('Invalid saved items')
            params=dict(p.split('=') for p in pick.params.split(','))
            names=[f'Q{i+1}' for i in cols]
            Xt,Xv=X[tr][:,cols],X[va][:,cols]
            print(f'k={k} fold={fold}: {names}, {pick.params}',flush=True)
            forest=RandomForest(int(params['B']),None,1,params['mf'],random_state=cfg['seed']+8,min_weight_leaf=int(params['leaf'])).fit(Xt,y[tr],w[tr])
            baseline=macro_f1(y[va],predict(forest,Xv),w[va])
            old=float(pick.outer_macro_f1)
            match=abs(baseline-old)<=0.000051
            if not match: print(f'WARNING: refitted score {baseline:.6f} differs from saved {old:.4f}; check environment/data',flush=True)
            meta=dict(k=k,fold=fold,mode=args.mode,items=pick['items'])
            baselines.append(dict(**meta,params=pick.params,baseline=baseline,saved_baseline=old,matched_saved=match))
            rng=np.random.default_rng(np.random.SeedSequence([SEED,k,fold]))
            for j,r,b,s,d in permutation(forest,Xv,y[va],w[va],args.repeats,rng):
                imp.append(dict(**meta,question=cols[j]+1,repeat=r,baseline=b,shuffled_macro_f1=s,drop=d))
            for row, rr in tree_results(Xt,y[tr],w[tr],Xv,y[va],w[va],forest,names,depths,args.tree_leaf):
                trees.append(dict(**meta,**row))
                for rule in rr: rules.append(dict(**meta,depth=row['depth'],model=row['model'],**rule))
            print(f'  Finished in {time.monotonic()-t:.1f}s; macro-F1={baseline:.4f}; saved score match={match}',flush=True)
    save_outputs(out,imp,trees,rules,baselines,ks,len(selected_folds))
    (out/'config.json').write_text(json.dumps(dict(k=ks,folds=selected_folds,mode=args.mode,depths=depths,repeats=args.repeats,tree_leaf=args.tree_leaf,nested_dir=args.nested_dir,seed=SEED),indent=2))
    print(f'Outputs written to {out}')

if __name__=='__main__': main()
