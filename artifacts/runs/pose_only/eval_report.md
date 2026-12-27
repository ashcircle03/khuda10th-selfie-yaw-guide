# Evaluation Report (yaw_ranker_pose_only_v2, seed=42)

- `person_leakage`: 0 (persons: train=85, val=18, test=18)
- `trainable_params`: 133 (head_hidden_dim=32, dropout=0.3)
- `best_epoch`: 1/30 (val_loss=0.69289)
- `val_sym_acc`: 0.5294 (9.0/17, 95% CI [0.310, 0.738])
- `test_vlm_acc`: 0.7391 (34.0/46, 95% CI [0.597, 0.844])
- `test_sym_acc`: 0.5000 (6.0/12, 95% CI [0.254, 0.746])
- `test_human_acc`: None
- `flip_equiv_rate`: 1.0000
- `non_frontal_rate`: 0.0000 (left=0.00, right=0.00)
