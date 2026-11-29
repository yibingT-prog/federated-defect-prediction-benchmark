"""Course's ten predefined single-parameter settings, including base."""
CONFIGS = {
    'base': {},
    'temperature_1': {'temperature': 1},
    'temperature_2': {'temperature': 2},
    'temperature_10': {'temperature': 10},
    'distill_epochs_5': {'distill_epochs': 5},
    'distill_epochs_15': {'distill_epochs': 15},
    'distill_epochs_20': {'distill_epochs': 20},
    'local_lr_0p0003': {'local_lr': 0.0003},
    'local_lr_0p003': {'local_lr': 0.003},
    'distill_lr_0p00003': {'distill_lr': 0.00003},
}
