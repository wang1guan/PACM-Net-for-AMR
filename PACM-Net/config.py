# ============================================
# config.py - 配置文件 (更新版，新增消融实验模型)
# ============================================
TIME_STEPS = 1024
HIDDEN_SIZE = 256
NUM_CLASSES = 23
NUM_LAYERS = 3
DROPOUT_RATE = 0.5
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
NUM_EPOCHS = 20
WEIGHT_DECAY = 1e-4

# === 新增：模型选择配置 ===
# 可选: 'LSTM', 'PETCGDNN', 'AMCNet', 'IQFormer', 'EnhancedLSTM', 'EnhancedLSTM_WoPhase', 'EnhancedLSTM_WoAttention', 'PADDNet', 'PACMNet'
MODEL_NAME = 'AMCNet'  # 可直接修改此处切换模型，如改为 'EnhancedLSTM_WoPhase'

# IQFormer 专用参数
STFT_N_FFT = 63  # 为了得到频率维度为32 (63//2+1=32)
STFT_HOP_LENGTH = 16 # 调整以匹配时间维度