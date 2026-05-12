# import pandas as pd
# df = pd.read_parquet('/orange/sgchen/muyang.li/workspace/randopt_lowrank/results/grp_existence_pilot/records.parts/part-000000.parquet')
# print('shape:', df.shape)
# print('cells:', df.groupby(['model','task','strategy_type','rank','module_group','sigma_target']).ngroups)
# print('per-cell N:', df.groupby(['model','task','strategy_type','rank','module_group','sigma_target']).size().describe())
# print('NaN/Inf score?', df['train_score'].isna().sum(), (~df['train_score'].between(0,1)).sum() if df['train_score'].max()<=1 else 'check scale')
# print(df.head())

# import pandas as pd, json
# df = pd.read_parquet('/orange/sgchen/muyang.li/workspace/randopt_lowrank/results/grp_existence_pilot/records.parts/part-000000.parquet')

# print('columns:')
# for c in df.columns:
#     sample = df[c].iloc[0]
#     print(f'  {c:30s} ({type(sample).__name__})  e.g. {str(sample)[:60]}')


# -------------------------------------------------------------------
# import numpy as np
# import json

# import glob, pandas as pd
# parts = sorted(glob.glob(
#     '/orange/sgchen/muyang.li/workspace/randopt_lowrank/'
#     'results/grp_existence_pilot/records.parts/part-*.parquet'
# ))
# df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
# print(f"loaded {len(parts)} part files, total rows: {len(df)}")

# # --------- 1. unpack rank from strategy_payload ----------
# def _rank(p):
#     try:    return json.loads(p).get('rank')
#     except: return None
# df['rank'] = df['strategy_payload'].map(_rank)

# # --------- 2. cell structure ----------
# cells = ['strategy_type', 'rank', 'module_group']
# print(f"shape: {df.shape}")
# print(f"\ncells (expect 3 — full, lora-r16, lora-r64):")
# print(df.groupby(cells, dropna=False).size().to_string())

# # --------- 3. score sanity ----------
# s = df['train_score']
# print(f"\ntrain_score: min={s.min():.3f}  max={s.max():.3f}  "
#       f"NaN={s.isna().sum()}  out_of_[0,1]={((s<0)|(s>1)).sum()}")

# # per_sample_correctness lengths should all == n_train_eval
# plen = df['per_sample_correctness'].map(len)
# nteval = df['n_train_eval']
# print(f"per_sample length == n_train_eval: {(plen == nteval).all()}")

# # train_score should equal mean of per_sample_correctness
# recomputed = df['per_sample_correctness'].map(lambda a: float(np.asarray(a).mean()))
# max_diff = (recomputed - s).abs().max()
# print(f"train_score vs mean(per_sample) max abs diff: {max_diff:.2e}")

# # --------- 4. rank → sigma_resolved scaling (the analytic check) ----------
# # In match_relative_frobenius mode, LoRA energy = σ² · r · d_out · d_in,
# # so to keep ‖ΔW‖/‖W‖ fixed across rank, σ ∝ 1/√r.
# print("\nLoRA σ_resolved per rank (expect σ_resolved ∝ 1/√rank):")
# lora = df[df['strategy_type'] == 'lora'].groupby('rank')['sigma_resolved'].first()
# print(lora.to_string())
# if len(lora) >= 2:
#     r1, r2 = lora.index[0], lora.index[-1]
#     observed = lora.iloc[0] / lora.iloc[-1]
#     expected = (r2 / r1) ** 0.5
#     print(f"  ratio σ(r={r1})/σ(r={r2}) = {observed:.4f}  "
#           f"expected √({r2}/{r1}) = {expected:.4f}  "
#           f"err={abs(observed-expected)/expected*100:.2f}%")

# # --------- 5. relative frobenius actually achieved ----------
# # In match_relative_frobenius mode, ‖ΔW_l‖_F / ‖W_l‖_F ≈ sigma_input per
# # TARGETED layer. Check this on one row per cell.
# print("\nrelative-Frobenius achieved per targeted layer (target=sigma_input=0.005):")
# for (st, rk, mg), grp in df.groupby(cells, dropna=False):
#     row = grp.iloc[0]
#     wn = json.loads(row['weight_norm_per_layer'])
#     dn = json.loads(row['delta_norm_per_layer'])
#     # only targeted layers have positive delta-norm
#     ratios = [dn[k] / wn[k] for k in dn if wn.get(k, 0) > 0 and dn[k] > 0]
#     ratios = np.array(ratios)
#     print(f"  {st:5s} rank={str(rk):4s} group={mg:10s}  "
#           f"n_layers={len(ratios):3d}  "
#           f"mean={ratios.mean():.4f}  "
#           f"std={ratios.std():.4f}  "
#           f"min={ratios.min():.4f}  max={ratios.max():.4f}")

# # --------- 6. seeds: contiguous? unique within cell? ----------
# print("\nseeds per cell (expect 50 unique, contiguous):")
# for keys, grp in df.groupby(cells, dropna=False):
#     seeds = sorted(grp['seed'].unique())
#     print(f"  {keys}  n_unique={len(seeds)}  range=[{seeds[0]}, {seeds[-1]}]  "
#           f"contiguous={(np.diff(seeds) == 1).all() if len(seeds) > 1 else True}")


# ------------------------------------------------------------------

import numpy as np

B = 0.73

cells = ['strategy_type', 'rank', 'module_group']
print(f"{'strat':6s} {'rank':5s} {'mg':10s}  "
      f"{'mean':>6s} {'best':>6s} {'oracle':>7s} {'mv':>6s} "
      f"{'δ(0)':>6s} {'δ(+5)':>6s} {'δ(+10)':>7s}")
print("-" * 90)

for (st, rk, mg), grp in df.groupby(cells, dropna=False):
    M = np.stack(grp['per_sample_correctness'].map(np.asarray).values)
    mean_acc   = grp['train_score'].mean()
    best_acc   = grp['train_score'].max()
    oracle_acc = M.any(axis=0).mean()
    mv_acc     = (M.mean(axis=0) > 0.5).mean()
    density_0  = (grp['train_score'] >= B).mean()
    density_5  = (grp['train_score'] >= B + 0.05).mean()
    density_10 = (grp['train_score'] >= B + 0.10).mean()

    print(f"{st:6s} {str(rk):5s} {mg:10s}  "
          f"{mean_acc:6.3f} {best_acc:6.3f} {oracle_acc:7.3f} {mv_acc:6.3f} "
          f"{density_0:6.2f} {density_5:6.2f} {density_10:7.2f}")