# ============================================
# model_selector.py - 模型选择器
# ============================================
import torch.nn as nn


def get_model(model_name, num_classes, sig_size):
    print(f"正在初始化模型: {model_name} ...")
    # 默认设置：不需要转置 (B, T, C)，不需要 STFT
    need_transpose = False
    need_stft = False
    if model_name == 'LSTM':
        from layers.radar_lstm_model import RadarLSTMModel
        model = RadarLSTMModel()
    elif model_name == 'PETCGDNN':
        from petcgdnn import PETCGDNN
        model = PETCGDNN(num_classes=num_classes, sig_size=sig_size)
        need_transpose = True
    elif model_name == 'AMCNet':
        from amcnet import amcnet
        model = amcnet(num_classes=num_classes, sig_size=sig_size)
        need_transpose = True
    elif model_name == 'IQFormer':
        from iqformer import iq_former_1024
        model = iq_former_1024(num_classes=num_classes, sig_size=sig_size)
        need_transpose = True
        need_stft = True
    elif model_name == 'EnhancedLSTM':  # 原始PASTFF-Net
        from enhanced_lstm_model import EnhancedLSTMModel
        model = EnhancedLSTMModel(num_classes=num_classes, sig_size=sig_size)
    elif model_name == 'EnhancedLSTM_WoPhase':  # 消融1：无相位变换
        from enhanced_lstm_wo_phase import EnhancedLSTMModelWoPhase
        model = EnhancedLSTMModelWoPhase(num_classes=num_classes, sig_size=sig_size)
    elif model_name == 'EnhancedLSTM_WoAttention':  # 消融2：无注意力
        from enhanced_lstm_wo_attention import EnhancedLSTMModelWoAttention
        model = EnhancedLSTMModelWoAttention(num_classes=num_classes, sig_size=sig_size)
    elif model_name == 'PADDNet':
        from paddmnet import PADDNet
        model = PADDNet(num_classes=num_classes, sig_size=sig_size)
        # PADDNet 内部自行处理 permute，不需要外部 transpose/STFT
    elif model_name == 'PACMNet':
        from pacmnet import PACMNet
        model = PACMNet(num_classes=num_classes, sig_size=sig_size)
        # PACMNet 内部自行处理 permute，不需要外部 transpose/STFT
    else:
        raise ValueError(f"未知的模型名称: {model_name}")
    return model, need_transpose, need_stft
