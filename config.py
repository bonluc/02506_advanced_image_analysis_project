


# Config for training
EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

# Config for data loading
PATCH_SIZE = 128
# Config for model
OUT_CHANNELS = 2


# Data augmentation config¨
augmentation_config = {
    'flip_horizontal': True,
    'flip_vertical': True,
    'rotate': 90,
    'scale': 1.0
    }