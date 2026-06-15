# ============================================
# main.py - 主训练脚本 (实验记录增强版)
# ============================================
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score, recall_score, accuracy_score
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 导入数据集和配置
from dataset_loader import DeepRadarDataset, MODULATION_TYPES
from torch.utils.data import DataLoader
from config import NUM_CLASSES, BATCH_SIZE, NUM_EPOCHS, HIDDEN_SIZE, DROPOUT_RATE, WEIGHT_DECAY
from config import TIME_STEPS, LEARNING_RATE

# 新增：从config导入模型名称
try:
    from config import MODEL_NAME, STFT_N_FFT, STFT_HOP_LENGTH
except ImportError:
    MODEL_NAME = 'AMCNet'
    STFT_N_FFT = 63
    STFT_HOP_LENGTH = 16

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据集路径
DATA_DIR = r'G:\2026年\2026年4月\20260429'


# ============================================
# 1. 模型选择器
# ============================================
def get_model(model_name, num_classes, sig_size):
    print(f"正在初始化模型: {model_name} ...")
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
    elif model_name == 'EnhancedLSTM':
        from enhanced_lstm_model import EnhancedLSTMModel
        model = EnhancedLSTMModel(num_classes=num_classes, sig_size=sig_size)
    elif model_name == 'EnhancedLSTM_WoPhase':
        from enhanced_lstm_wo_phase import EnhancedLSTMModelWoPhase
        model = EnhancedLSTMModelWoPhase(num_classes=num_classes, sig_size=sig_size)
    elif model_name == 'EnhancedLSTM_WoAttention':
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
    elif model_name == 'PASTFFNetV2':
        from pastffnet_v2 import PASTFFNetV2
        model = PASTFFNetV2(num_classes=num_classes, sig_size=sig_size)

    else:
        raise ValueError(f"未知的模型名称: {model_name}")

    return model, need_transpose, need_stft


# ============================================
# 2. 工具函数
# ============================================
def compute_stft(x, n_fft=63, hop_length=16):
    x_complex = torch.complex(x[:, 0, :], x[:, 1, :])
    stft_result = torch.stft(
        x_complex,
        n_fft=n_fft,
        hop_length=hop_length,
        center=True,
        return_complex=True,
        window=torch.hann_window(n_fft, device=x.device)
    )
    stft_mag = torch.abs(stft_result)
    return stft_mag.unsqueeze(1)


def get_model_complexity(model, input_shape, stft_shape, device, need_stft=False):
    """计算模型参数量和 FLOPs"""

    class _IQFormerWrapper(nn.Module):
        """包装器：让 thop 将 (x, stft) 正确传递给 IQFormer 的 forward"""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x, stft):
            return self.model((x, stft))

    try:
        from thop import profile

        if need_stft:
            wrapper = _IQFormerWrapper(model)
            x = torch.randn(*input_shape).to(device)
            stft = torch.randn(*stft_shape).to(device)
            flops, params = profile(wrapper, inputs=(x, stft), verbose=False)
        else:
            dummy_input = torch.randn(*input_shape).to(device)
            flops, params = profile(model, inputs=(dummy_input,), verbose=False)

        return flops, params
    except ImportError:
        print("警告: 未安装 'thop' 库，无法计算 FLOPs。请运行 'pip install thop'")
        params = sum(p.numel() for p in model.parameters())
        return 0, params
    except Exception as e:
        print(f"计算 FLOPs 出错: {e}")
        params = sum(p.numel() for p in model.parameters())
        return 0, params


def compute_stft_time_length(sig_len, n_fft, hop_length):
    """计算 STFT 输出的时间帧数（center=True）"""
    padded_len = sig_len + (n_fft - 1)
    return (padded_len - n_fft) // hop_length + 1


# ============================================
# 3. 训练与验证逻辑
# ============================================
def train(model, device, train_loader, optimizer, epoch, need_transpose, need_stft):
    model.train()
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    start_time = time.time()

    for batch_idx, (data, target, snr) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        if need_transpose:
            data = data.permute(0, 2, 1)

        model_input = data
        if need_stft:
            stft_data = compute_stft(data, n_fft=STFT_N_FFT, hop_length=STFT_HOP_LENGTH)
            stft_data = stft_data.to(device)
            model_input = (data, stft_data)

        optimizer.zero_grad()
        output = model(model_input)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

    epoch_time = time.time() - start_time
    return running_loss / len(train_loader), epoch_time


def validate(model, device, val_loader, need_transpose, need_stft):
    model.eval()
    val_loss = 0.0
    correct = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for data, target, snr in val_loader:
            data, target = data.to(device), target.to(device)

            if need_transpose:
                data = data.permute(0, 2, 1)

            model_input = data
            if need_stft:
                stft_data = compute_stft(data, n_fft=STFT_N_FFT, hop_length=STFT_HOP_LENGTH)
                stft_data = stft_data.to(device)
                model_input = (data, stft_data)

            output = model(model_input)
            val_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    val_loss /= len(val_loader.dataset)
    accuracy = correct / len(val_loader.dataset)
    print(f'Validation set: Average loss: {val_loss:.4f}, Accuracy: {accuracy:.4f}')
    return val_loss, accuracy


def get_all_predictions(model, device, loader, need_transpose, need_stft):
    model.eval()
    all_labels = []
    all_preds = []
    all_snrs = []

    total_inference_time = 0.0
    total_samples = 0
    warmup_done = False

    with torch.no_grad():
        for data, target, snr in loader:
            data, target = data.to(device), target.to(device)

            if need_transpose:
                data = data.permute(0, 2, 1)

                # ============ 完整计时：预处理 + 前向推理 ============
            if device.type == 'cuda':
                torch.cuda.synchronize()

            start = time.time()

            model_input = data
            if need_stft:
                stft_data = compute_stft(data, n_fft=STFT_N_FFT, hop_length=STFT_HOP_LENGTH)
                stft_data = stft_data.to(device)
                model_input = (data, stft_data)

            output = model(model_input)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()
            # ================================================

            pred = output.argmax(dim=1)
            all_labels.append(target.cpu().numpy())
            all_preds.append(pred.cpu().numpy())
            all_snrs.append(snr.cpu().numpy())

            if not warmup_done:
                warmup_done = True
                continue

            total_inference_time += (end - start)
            total_samples += data.size(0)

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_snrs = np.concatenate(all_snrs)
    avg_inference_time = total_inference_time / total_samples if total_samples > 0 else 0

    return all_labels, all_preds, all_snrs, avg_inference_time


# ============================================
# 4. 绘图逻辑
# ============================================
def plot_and_save_figures(all_labels, all_preds, all_snrs, unique_snrs, result_dir):
    avg_accuracy_list = []
    for snr in unique_snrs:
        idx = np.where(all_snrs == snr)[0]
        correct = np.sum(all_preds[idx] == all_labels[idx])
        total = len(idx)
        acc = correct / total if total > 0 else 0
        avg_accuracy_list.append(acc)

    plt.figure(figsize=(10, 6))
    plt.plot(unique_snrs, avg_accuracy_list, marker='o', linestyle='-', color='b', label=f'{MODEL_NAME}')
    plt.title(f'Classification Accuracy vs SNR ({MODEL_NAME})')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.savefig(os.path.join(result_dir, 'plot_accuracy_vs_snr.png'))
    plt.close()

    target_snr = -4
    idx = np.where(all_snrs == target_snr)[0]
    cm = confusion_matrix(all_labels[idx], all_preds[idx])
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(14, 12))
    sns.heatmap(cm_normalized, annot=False, fmt=".2f", cmap='Blues',
                xticklabels=MODULATION_TYPES, yticklabels=MODULATION_TYPES)
    plt.title(f'Confusion Matrix ({MODEL_NAME}) at SNR = {target_snr} dB')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'plot_confusion_matrix.png'))
    plt.close()


# ============================================
# 5. 主函数
# ============================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    result_dir = os.path.join('20260609', MODEL_NAME)
    os.makedirs(result_dir, exist_ok=True)
    print(f"实验结果将保存至: {result_dir}")

    print("加载数据中...")
    train_dataset = DeepRadarDataset(DATA_DIR, mode='train')
    val_dataset = DeepRadarDataset(DATA_DIR, mode='val')
    test_dataset = DeepRadarDataset(DATA_DIR, mode='test')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model, need_transpose, need_stft = get_model(MODEL_NAME, NUM_CLASSES, TIME_STEPS)
    model = model.to(device)
    print(model)

    # ============ 计算模型复杂度 ============
    # DataLoader 输出形状: (B, T, C) = (B, TIME_STEPS, 2)
    # need_transpose=True  → 模型实际接收: (B, C, T) = (B, 2, TIME_STEPS)
    # need_transpose=False → 模型实际接收: (B, T, C) = (B, TIME_STEPS, 2)
    if need_transpose:
        input_shape = (1, 2, TIME_STEPS)  # 模型接收的 IQ 分支形状
    else:
        input_shape = (1, TIME_STEPS, 2)  # 模型接收的形状

    if need_stft:
        # STFT 形状: (B, 1, freq_bins, time_frames)
        freq_bins = STFT_N_FFT // 2 + 1  # 63 // 2 + 1 = 32
        time_frames = compute_stft_time_length(TIME_STEPS, STFT_N_FFT, STFT_HOP_LENGTH)
        stft_shape = (1, 1, freq_bins, time_frames)
        flops, params = get_model_complexity(model, input_shape, stft_shape, device, need_stft=True)
    else:
        flops, params = get_model_complexity(model, input_shape, None, device, need_stft=False)

    if flops > 0:
        print(f"参数量: {params / 1e6:.2f} M, FLOPs: {flops / 1e6:.2f} M")
    else:
        print(f"参数量: {params / 1e6:.2f} M, FLOPs: 计算失败")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_val_accuracy = 0.0
    patience_counter = 0
    max_patience = 5
    model_save_path = os.path.join(result_dir, f'best_model_{MODEL_NAME}.pth')

    training_log = []
    print(f"开始训练 {MODEL_NAME} ...")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, epoch_time = train(model, device, train_loader, optimizer, epoch, need_transpose, need_stft)
        val_loss, val_accuracy = validate(model, device, val_loader, need_transpose, need_stft)

        scheduler.step(val_accuracy)

        print(
            f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Time: {epoch_time:.2f}s')

        training_log.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'epoch_time_sec': epoch_time
        })

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"保存最佳模型，验证准确率: {best_val_accuracy:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"验证准确率在 {max_patience} 个epoch内未提升，停止训练。")
                break

    pd.DataFrame(training_log).to_csv(os.path.join(result_dir, 'training_log.csv'), index=False)

    # ================== 详细测试评估 ==================
    print(f"\n加载最佳模型 {model_save_path} 进行测试评估...")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()

    print("正在获取测试集预测结果...")
    all_labels, all_preds, all_snrs, avg_inference_time = get_all_predictions(
        model, device, test_loader, need_transpose, need_stft
    )

    overall_acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    macro_recall = recall_score(all_labels, all_preds, average='macro')
    kappa = cohen_kappa_score(all_labels, all_preds)

    print(f"\n====== 最终测试结果 ({MODEL_NAME}) ======")
    print(f"Overall Accuracy: {overall_acc:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Kappa Score: {kappa:.4f}")
    print(f"Avg Inference Time: {avg_inference_time * 1000:.4f} ms/sample")

    unique_snrs = sorted(np.unique(all_snrs))
    snr_metrics = []
    modulation_matrix = {mod: [] for mod in MODULATION_TYPES}
    modulation_matrix['SNR'] = unique_snrs

    for snr in unique_snrs:
        idx = np.where(all_snrs == snr)[0]
        snr_labels = all_labels[idx]
        snr_preds = all_preds[idx]

        acc = accuracy_score(snr_labels, snr_preds)
        f1 = f1_score(snr_labels, snr_preds, average='macro')
        rec = recall_score(snr_labels, snr_preds, average='macro')
        snr_metrics.append({
            'SNR': snr,
            'Accuracy': acc,
            'F1_Score': f1,
            'Recall': rec,
            'Samples': len(idx)
        })

        for cls_idx, cls_name in enumerate(MODULATION_TYPES):
            cls_idx_in_snr = np.where(snr_labels == cls_idx)[0]
            if len(cls_idx_in_snr) > 0:
                cls_acc = np.sum(snr_preds[cls_idx_in_snr] == cls_idx) / len(cls_idx_in_snr)
            else:
                cls_acc = 0
            modulation_matrix[cls_name].append(cls_acc)

    summary_df = pd.DataFrame([{
        'Model': MODEL_NAME,
        'Parameters_M': round(params / 1e6, 2),
        'FLOPs_M': round(flops / 1e6, 2) if flops else 'N/A',
        'Overall_Acc': overall_acc,
        'Macro_F1': macro_f1,
        'Macro_Recall': macro_recall,
        'Kappa': kappa,
        'Avg_Inference_ms': avg_inference_time * 1000,
        'Best_Val_Acc': best_val_accuracy
    }])
    summary_df.to_csv(os.path.join(result_dir, 'summary.csv'), index=False)

    pd.DataFrame(snr_metrics).to_csv(os.path.join(result_dir, 'test_metrics_per_snr.csv'), index=False)

    mod_df_data = []
    for i, mod_name in enumerate(MODULATION_TYPES):
        row = {'Modulation': mod_name}
        for j, snr in enumerate(unique_snrs):
            row[f'SNR_{snr}dB'] = modulation_matrix[mod_name][j]
        mod_df_data.append(row)
    pd.DataFrame(mod_df_data).to_csv(os.path.join(result_dir, 'modulation_accuracy_matrix.csv'), index=False)

    cm_total = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm_total, index=MODULATION_TYPES, columns=MODULATION_TYPES)
    cm_df.to_csv(os.path.join(result_dir, 'confusion_matrix_data.csv'))

    plot_and_save_figures(all_labels, all_preds, all_snrs, unique_snrs, result_dir)

    print(f"\n所有结果已保存至文件夹: {result_dir}")


if __name__ == '__main__':
    main()
