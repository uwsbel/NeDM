# Ball 1M / 3M: the 3T's TokenNets with MLP trunks

- `mlp.py`: the MLP trunk, `mlpify`, and `load_mlp_bundle(path, which)`. Use the latter, not
  `load_model`, because the trunks differ.
- `train_3m.py`: core, collision and contact all MLPs, on the 3T's full schedule
  (`train-model-3m`). Job: `job_3m.sbatch`.
- `train_1m.py`: the core MLP alone, on the 3T's co-training (`train-model-1m`). Job: `job_1m.sbatch`.
- `train_1m.py --loss unified`: option C (`../ball_1t_fair/unified.py`). It also refits the core's
  `out_std` to the unified unit (`train-model-1m-unified`). Job: `job_1m_unified.sbatch`
  (`CF=`, `RW=` to change the contact fraction or the rollout weight).
