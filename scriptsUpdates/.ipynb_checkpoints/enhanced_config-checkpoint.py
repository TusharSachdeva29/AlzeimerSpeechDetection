import torch

# -- Project Paths --
DATA_DIR = "../data/pitt"
OUTPUT_CSV_PATH = "../data/metadata.csv"
MODELS_DIR = "../models"
RESULTS_DIR = "../results"

# -- Audio & Text Processing --
SAMPLE_RATE = 16000
# Upgraded backbone for higher accuracy
ACOUSTIC_MODEL_NAME = "facebook/wav2vec2-large-960h"  # hidden size = 1024
LINGUISTIC_MODEL_NAME = "bert-base-uncased"          # hidden size = 768

# -- Model Hyperparameters --
ACOUSTIC_DIM = 1024
LINGUISTIC_DIM = 768
NUM_ATTENTION_LAYERS = 3
DROPOUT = 0.2

# Prosodic features (librosa)
PROSODIC_FEATURE_DIM = 6
PROSODIC_NORM = [150.0, 50.0, 1.0, 0.5, 0.2, 2000.0]
PROSODIC_CLIP_MIN = [50.0, 0.0, 0.0, 0.0, 0.0, 500.0]
PROSODIC_CLIP_MAX = [350.0, 150.0, 1.0, 1.0, 0.6, 6000.0]

# Paralinguistic features (spaCy)
PARALINGUISTIC_FEATURE_DIM = 4
PARALINGUISTIC_NORM = [120.0, 1.0, 1.0, 20.0]
PARALINGUISTIC_CLIP_MIN = [1.0, 0.0, 0.0, 1.0]
PARALINGUISTIC_CLIP_MAX = [250.0, 1.0, 1.0, 50.0]

# -- Training Hyperparameters --
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2                         # physical batch (use accumulation below)
GRADIENT_ACCUMULATION_STEPS = 8        # effective batch size = 16
EPOCHS = 80
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-3
GRAD_CLIP_NORM = 1.0
WARMUP_RATIO = 0.1
PATIENCE = 15

# -- Audio Length Control --
MAX_AUDIO_SECONDS = 12  # center-crop in collator for memory stability

# -- Data Augmentation (fast, on waveform) --
USE_SPECAUGMENT = True
TIME_MASK_RATIO = 0.05            # each time mask ~5% of samples
N_TIME_MASKS = 2
USE_SPEED_PERTURB = True
SPEED_PERTURB_RATES = [0.9, 0.95, 1.0, 1.05, 1.1]

# -- Progressive Fine-tuning --
FINE_TUNE_ACOUSTIC_LAST_N = 4     # unfreeze last N wav2vec2 encoder blocks
FINE_TUNE_LINGUISTIC_LAST_N = 2   # unfreeze last N bert encoder blocks
FINE_TUNE_START_EPOCH = 10        # start unfreezing from this epoch

# -- Cross-validation --
K_FOLDS = 10
RANDOM_SEED = 42

# -- LR Scheduling --
USE_COSINE_SCHEDULE = True
LR_MIN_RATIO = 0.01               # min LR = LR * LR_MIN_RATIO
