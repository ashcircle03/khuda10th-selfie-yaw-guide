# Evaluation Report (yaw_ranker_image_yaw_v2, seed=42)

- `person_leakage`: 0 (persons: train=85, val=18, test=18)
- `trainable_params`: 26,245 (head_hidden_dim=32, dropout=0.3)
- `best_epoch`: 19/30 (val_loss=0.68995)
- `val_sym_acc`: 0.8824 (15.0/17, 95% CI [0.657, 0.967])
- `test_vlm_acc`: 0.9130 (42.0/46, 95% CI [0.797, 0.966])
- `test_sym_acc`: 0.9167 (11.0/12, 95% CI [0.646, 0.985])
- `test_human_acc`: None
- `flip_equiv_rate`: 1.0000
- `non_frontal_rate`: 0.5357 (left=0.04, right=0.18)
