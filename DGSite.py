
import numpy as np
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torch_geometric.nn as pyg_nn
from torch_geometric.data import Batch
from sklearn.metrics import matthews_corrcoef, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
import matplotlib.pyplot as plt
import logging
import argparse
import warnings
from tqdm import tqdm
import einops
from torch.nn.init import trunc_normal_


# 忽略警告
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 设置参数
parser = argparse.ArgumentParser()
parser.add_argument("--dataset_path", type=str, default='D:/zxm/paper2/train-example/structure/')
parser.add_argument("--feature_path", type=str, default='D:/zxm/paper2/train-example/prottrans/')
parser.add_argument('--fasta_file', type=str, default='D:/zxm/paper2/train-example/data1193.fasta')
parser.add_argument('--output_model', type=str, default='D:/zxm/paper2/mgca/Model-dat-gat-stru-0.85-10fold1/')
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=0.0005)
parser.add_argument('--weight_decay', type=float, default=1e-5)
parser.add_argument('--gat_base_dim', type=int, default=202)
parser.add_argument('--plm_input_dim', type=int, default=2304) 
parser.add_argument('--combined_input_dim', type=int, default=2506)  
parser.add_argument('--transformer_output_dim', type=int, default=128)  
parser.add_argument('--gat_input_dim', type=int, default=2634)  
parser.add_argument('--gat_hidden_dim', type=int, default=128)
parser.add_argument('--gat_output_dim', type=int, default=64)
parser.add_argument('--t_hidden_dim', type=int, default=512)
parser.add_argument('--t_output_dim', type=int, default=128)
parser.add_argument('--seed', type=int, default=1997)
parser.add_argument('--focal_weight', type=float, default=0.7, help='控制焦点损失的权重')
parser.add_argument('--focal_gamma', type=float, default=2, help='控制焦点损失中对难分样本的关注度')
parser.add_argument('--focal_alpha', type=str, default='0.25,0.75')
args = parser.parse_args()


class ProteinRNABindingModel(nn.Module):
    def __init__(self, gat_input_dim, plm_input_dim, gcn_hidden_dim=128, gat_output_dim=64):
        super(ProteinRNABindingModel, self).__init__()
  
        self.gat_5A = GATFeatureExtractor(gat_input_dim, gat_hidden_dim, gat_output_dim, heads=4, dropout=0.5)
        self.gat_10A = GATFeatureExtractor(gat_input_dim, gat_hidden_dim, gat_output_dim, heads=4, dropout=0.5)
        self.gat_15A = GATFeatureExtractor(gat_input_dim, gat_hidden_dim, gat_output_dim, heads=4, dropout=0.5)
        
        self.task = Task(plm_input_dim) 
        self.attention_weights = nn.Parameter(torch.ones(3, 1) / 3.0)
        self.softmax = nn.Softmax(dim=0)
        self.classifier = nn.Sequential(
            nn.Linear(gcn_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, node_x, edge_index_5A, edge_index_10A, edge_index_15A, batch_idx, plm_features, seq_lengths):
        batch_size = plm_features.size(0)
        shared_features = self.task(plm_features, seq_lengths)  # [batch_size, max_seq_len, 128]
        
        # 拼接原始特征与Transformer输出特征
        gat_input = torch.cat([node_x, node_shared_features], dim=-1)  # [total_nodes, gcn_input_dim]
        
        # GAT特征提取（多尺度）
        gat_feat_5A = self.gat_5A(gat_input, edge_index_5A)    # [total_nodes, gcn_output_dim]
        gat_feat_10A = self.gat_10A(gat_input, edge_index_10A)  # [total_nodes, gcn_output_dim]
        gat_feat_15A = self.gat_15A(gat_input, edge_index_15A)  # [total_nodes, gcn_output_dim]
        
        # 动态融合不同尺度的GAT特征
        norm_weights = self.softmax(self.attention_weights)  # [3, 1]
        fused_gat_features = (
            norm_weights[0] * gat_feat_5A + 
            norm_weights[1] * gat_feat_10A + 
            norm_weights[2] * gat_feat_15A
        )  # [total_nodes, gcn_output_dim]
        
        # 节点级别分类
        output = self.classifier(fused_gat_features)
        return output.squeeze(-1)  # [total_nodes]


def cross_validation(data, labels, args, n_folds=10):
    
    # 设置随机种子
    set_seed(args.seed)

    # 准备数据
    all_names = list(data.keys())
    random.shuffle(all_names)

    # 分割数据为n折
    fold_size = len(all_names) // n_folds
    folds = []
    for i in range(n_folds):
        if i == n_folds - 1:  # 最后一折可能包含剩余的所有样本
            fold = all_names[i * fold_size:]
        else:
            fold = all_names[i * fold_size:(i + 1) * fold_size]
        folds.append(fold)

    # 存储每一折的结果
    results = []

    # 对每一折进行训练和测试
    for fold_idx, test_fold in enumerate(folds):
        print(f"\n===== 开始第 {fold_idx + 1}/{n_folds} 折 =====")

        # 当前折的测试集
        test_names = test_fold

        # 其他折作为训练集和验证集
        train_val_names = [name for name in all_names if name not in test_names]

        # 将训练验证集按8:2分割
        train_size = int(len(train_val_names) * 0.8)
        train_names = train_val_names[:train_size]
        valid_names = train_val_names[train_size:]

        # 创建当前折的输出目录
        fold_output_dir = os.path.join(args.output_model, f"fold_{fold_idx + 1}")
        os.makedirs(fold_output_dir, exist_ok=True)

        # 保存当前参数
        current_args = args
        current_args.output_model = fold_output_dir

        # 计算训练集、验证集和测试集的残基数及正负样本数
        train_total_residues, train_positive_residues, train_negative_residues = count_samples(data, labels,
                                                                                               train_names)
        valid_total_residues, valid_positive_residues, valid_negative_residues = count_samples(data, labels,
                                                                                               valid_names)
        test_total_residues, test_positive_residues, test_negative_residues = count_samples(data, labels, test_names)

        print(f"训练集大小: {len(train_names)}, 残基数: {train_total_residues}, 正样本数: {train_positive_residues}, 负样本数: {train_negative_residues}")
        print(f"验证集大小: {len(valid_names)}, 残基数: {valid_total_residues}, 正样本数: {valid_positive_residues}, 负样本数: {valid_negative_residues}")
        print(f"测试集大小: {len(test_names)}, 残基数: {test_total_residues}, 正样本数: {test_positive_residues}, 负样本数: {test_negative_residues}")

        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化数据集
        dataset = ProteinGraphDataset(data, labels, range(len(data)), current_args, device=device)

        # 配置日志记录
        log_path = os.path.join(fold_output_dir, 'training.log')
        logging.basicConfig(filename=log_path, level=logging.INFO, format='%(asctime)s - %(message)s', force=True)

        # 数据加载器
        train_subsampler = SubsetRandomSampler([i for i, name in enumerate(all_names) if name in train_names])
        val_subsampler = SubsetRandomSampler([i for i, name in enumerate(all_names) if name in valid_names])
        test_subsampler = SubsetRandomSampler([i for i, name in enumerate(all_names) if name in test_names])

        train_loader = DataLoader(dataset, batch_size=current_args.batch_size, sampler=train_subsampler,
                                  collate_fn=collate_fn)
        val_loader = DataLoader(dataset, batch_size=current_args.batch_size, sampler=val_subsampler,
                                collate_fn=collate_fn)
        test_loader = DataLoader(dataset, batch_size=current_args.batch_size, sampler=test_subsampler,
                                 collate_fn=collate_fn)

        # 获取特征维度
        # 获取实际特征维度（确保这里正确计算）
        first_sample = next(iter(train_loader))
        actual_plm_input_dim = first_sample["prot_input"].size(-1)  # 获取最后一个维度（特征维度）
        actual_gcn_input_dim = first_sample["node_x"].size(1) + args.transformer_output_dim
    
        print(f"实际PLM特征维度: {actual_plm_input_dim}")  # 检查是否为1053（根据错误）
        print(f"实际GCN输入维度: {actual_gcn_input_dim}")
    
    # 初始化模型时传入实际PLM维度
        model = ProteinRNABindingModel(
        gcn_input_dim=actual_gcn_input_dim,
        plm_input_dim=actual_plm_input_dim,  # 传入实际维度
        gcn_hidden_dim=current_args.gcn_hidden_dim,
        gcn_output_dim=current_args.gcn_output_dim
    ).to(device)

        # 定义损失函数和优化器
        criterion = ABLFocalLoss(num_classes=2, focal_weight=args.focal_weight, focal_gamma=args.focal_gamma,
                                 focal_alpha=args.focal_alpha).to(device)
        optimizer = optim.Adam(list(model.parameters()) + list(criterion.parameters()),
                               lr=current_args.lr * 1.2,
                               weight_decay=current_args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=5, verbose=True)

        # 添加早停机制
        early_stopping_patience = 8
        early_stopping_counter = 0
        early_stopping_min_delta = 0.00001

        # 训练循环
        best_val_loss = float('inf')
        best_val_auc = 0.0
        #best_val_mcc = 0.0
        best_model_state = None
        best_criterion_state = None
        train_losses = []
        val_losses = []
        train_aucs = []
        val_aucs = []

        for epoch in range(current_args.epochs):
            # 训练阶段
            model.train()
            criterion.train()
            train_loss = 0.0
            train_preds = []
            train_targets = []

            for batch in tqdm(train_loader, desc=f"Fold {fold_idx + 1}/{n_folds}, Epoch {epoch + 1}/{current_args.epochs} [Train]"):
                # 将数据移动到设备
                prot_input = batch["prot_input"].to(device)
                node_x = batch["node_x"].to(device)
                edge_index_5A = batch["edge_index_5A"].to(device)
                edge_index_10A = batch["edge_index_10A"].to(device)
                edge_index_15A = batch["edge_index_15A"].to(device)
                batch_idx = batch["batch_idx"].to(device)
                targets = batch["y"].to(device)  # 节点级别的标签
                seq_lengths = batch["seq_lengths"].to(device)

                optimizer.zero_grad()

                outputs = model(node_x, edge_index_5A, edge_index_10A, edge_index_15A, batch_idx, prot_input, seq_lengths)
                outputs_2cls = outputs.unsqueeze(1)
                outputs_2cls = torch.cat([1 - outputs_2cls, outputs_2cls], dim=1)

                loss = criterion(outputs_2cls, targets)

                # 反向传播和优化
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * targets.size(0)

                with torch.no_grad():
               
                    probs = criterion(outputs_2cls, None)
                train_preds.extend(probs[:, 1].detach().cpu().numpy())
                train_targets.extend(targets.cpu().numpy())

            # 计算训练指标
            train_loss = train_loss / len(train_loader.dataset)
            train_auc = roc_auc_score(train_targets, train_preds)
            train_losses.append(train_loss)
            train_aucs.append(train_auc)

            # 验证阶段
            model.eval()
            criterion.eval()
            val_loss = 0.0
            val_preds = []
            val_targets = []
            val_names = []
            val_positions = []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Fold {fold_idx + 1}/{n_folds}, Epoch {epoch + 1}/{current_args.epochs} [Val]"):
                    # 将数据移动到设备
                    prot_input = batch["prot_input"].to(device)
                    node_x = batch["node_x"].to(device)
                    edge_index_5A = batch["edge_index_5A"].to(device)
                    edge_index_10A = batch["edge_index_10A"].to(device)
                    edge_index_15A = batch["edge_index_15A"].to(device)
                    batch_idx = batch["batch_idx"].to(device)
                    targets = batch["y"].to(device)
                    seq_lengths = batch["seq_lengths"].to(device)
                    names = batch["names"]
                    positions = batch["positions"]

                    outputs = model(node_x, edge_index_5A, edge_index_10A, edge_index_15A, batch_idx, prot_input, seq_lengths)
                    outputs_2cls = outputs.unsqueeze(1)
                    outputs_2cls = torch.cat([1 - outputs_2cls, outputs_2cls], dim=1)                   
                    loss = criterion(outputs_2cls, targets)

                    val_loss += loss.item() * targets.size(0)

                    probs = criterion(outputs_2cls, None)
                    val_preds.extend(probs[:, 1].detach().cpu().numpy())
                    val_targets.extend(targets.cpu().numpy())
                    val_names.extend(names)
                    val_positions.extend(positions)

            # 计算验证指标
            val_loss = val_loss / len(val_loader.dataset)
            val_auc = roc_auc_score(val_targets, val_preds)
            val_losses.append(val_loss)
            val_aucs.append(val_auc)

            # 学习率调整
            scheduler.step(val_loss)

            # 计算其他评估指标
            val_preds_binary = (np.array(val_preds) > 0.5).astype(int)
            val_precision = precision_score(val_targets, val_preds_binary)
            val_recall = recall_score(val_targets, val_preds_binary)
            val_f1 = f1_score(val_targets, val_preds_binary)
            val_mcc = matthews_corrcoef(val_targets, val_preds_binary)

            # 记录训练信息
            log_message = (f'Fold {fold_idx + 1}/{n_folds}, Epoch {epoch + 1}/{current_args.epochs}, '
                           f'Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}, '
                           f'Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}, '
                           f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, '
                           f'Val F1: {val_f1:.4f}, Val MCC: {val_mcc:.4f}')
            print(log_message)
            logging.info(log_message)

            improved = False
            if val_auc > best_val_auc + early_stopping_min_delta:
                best_val_auc = val_auc
                best_model_state = model.state_dict().copy()
                best_criterion_state = criterion.state_dict().copy()
                torch.save({
                    'model': model.state_dict(),
                    'criterion': criterion.state_dict(),
                    'focal_weight': args.focal_weight
                }, os.path.join(fold_output_dir, 'best_model_auc.pth'))
                print(f"保存最佳AUC模型，验证AUC: {val_auc:.4f}")
                logging.info(f"保存最佳AUC模型，验证AUC: {val_auc:.4f}")
                improved = True

            if val_loss < best_val_loss - early_stopping_min_delta:
                best_val_loss = val_loss
                torch.save({
                    'model': model.state_dict(),
                    'criterion': criterion.state_dict(),
                    'focal_weight': args.focal_weight
                }, os.path.join(fold_output_dir, 'best_model_loss.pth'))
                print(f"保存最佳Loss模型，验证Loss: {val_loss:.4f}")
                logging.info(f"保存最佳Loss模型，验证Loss: {val_loss:.4f}")
                improved = True

            # 早停检查
            if not improved:
                early_stopping_counter += 1
                print(f"早停计数: {early_stopping_counter}/{early_stopping_patience}")
                logging.info(f"早停计数: {early_stopping_counter}/{early_stopping_patience}")
                if early_stopping_counter >= early_stopping_patience:
                    print(f"早停触发! 验证性能在 {early_stopping_patience} 轮内未改善")
                    logging.info(f"早停触发! 验证性能在 {early_stopping_patience} 轮内未改善")
                    break
            else:
                early_stopping_counter = 0


        # 加载最佳模型（基于AUC）
        model.load_state_dict(best_model_state)
        criterion.load_state_dict(best_criterion_state)

       
        model.eval()
        criterion.eval()
        test_preds = []
        test_targets = []
        test_names = []
        test_positions = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Fold {fold_idx + 1}/{n_folds} 测试集评估"):
                # 将数据移动到设备
                prot_input = batch["prot_input"].to(device)
                node_x = batch["node_x"].to(device)
                edge_index_5A = batch["edge_index_5A"].to(device)
                edge_index_10A = batch["edge_index_10A"].to(device)
                edge_index_15A = batch["edge_index_15A"].to(device)
                batch_idx = batch["batch_idx"].to(device)
                targets = batch["y"].to(device)
                seq_lengths = batch["seq_lengths"].to(device)
                names = batch["names"]
                positions = batch["positions"]

                outputs = model(node_x, edge_index_5A, edge_index_10A, edge_index_15A, batch_idx, prot_input, seq_lengths)
                outputs_2cls = outputs.unsqueeze(1)
                outputs_2cls = torch.cat([1 - outputs_2cls, outputs_2cls], dim=1)
				
                probs = criterion(outputs_2cls, None, test_dist=test_dist)

                test_preds.extend(probs[:, 1].detach().cpu().numpy())
                test_targets.extend(targets.cpu().numpy())
                test_names.extend(names)
                test_positions.extend(positions)

        test_preds_binary = (np.array(test_preds) > 0.5).astype(int)
        test_auc = roc_auc_score(test_targets, test_preds)
        test_aupr = average_precision_score(test_targets, test_preds)
        test_precision = precision_score(test_targets, test_preds_binary)
        test_recall = recall_score(test_targets, test_preds_binary)
        test_f1 = f1_score(test_targets, test_preds_binary)
        test_mcc = matthews_corrcoef(test_targets, test_preds_binary)
        tn, fp, fn, tp = confusion_matrix(test_targets, test_preds_binary).ravel()
        specificity = tn / (tn + fp)

        test_results = {
            'fold': fold_idx + 1,
            'auc': test_auc,
            'aupr': test_aupr,
            'precision': test_precision,
            'recall': test_recall,
            'specificity': specificity,
            'f1': test_f1,
            'mcc': test_mcc,
            'tn': tn,
            'fp': fp,
            'fn': fn,
            'tp': tp
        }

        results.append(test_results)

    # 计算所有折的平均结果
    avg_results = {
        'auc': np.mean([r['auc'] for r in results]),
        'aupr': np.mean([r['aupr'] for r in results]),
        'precision': np.mean([r['precision'] for r in results]),
        'recall': np.mean([r['recall'] for r in results]),
        'specificity': np.mean([r['specificity'] for r in results]),
        'f1': np.mean([r['f1'] for r in results]),
        'mcc': np.mean([r['mcc'] for r in results])
    }

    # 配置主日志记录
    main_log_path = os.path.join(args.output_model, 'cross_validation.log')
    with open(main_log_path, 'w') as f:
        f.write(avg_results_str)

    return results, avg_results, std_results


# 修改主函数
def main():
    # 设置随机种子
    set_seed(args.seed)

    # 加载数据
    data = {}
    labels = {}

    # 从FASTA文件加载数据
    with open(args.fasta_file) as r1:
        fasta_ori = r1.readlines()

    for i in range(0, len(fasta_ori), 3):
        if i + 2 < len(fasta_ori):  
            name = fasta_ori[i].strip().split('>')[1]
            seq = fasta_ori[i + 1].strip()
            label = fasta_ori[i + 2].strip()

            data[name] = seq
            label = list(map(int, label))
            labels[name] = label

    print(f"加载了 {len(data)} 个蛋白质序列")

    # 确保输出目录存在
    os.makedirs(args.output_model, exist_ok=True)

    # 执行十折交叉验证
    results, avg_results, std_results = cross_validation(data, labels, args, n_folds=10)

    print(f"十折交叉验证完成")
    print(f"平均AUC: {avg_results['auc']:.4f} ± {std_results['auc']:.4f}")
    print(f"平均F1: {avg_results['f1']:.4f} ± {std_results['f1']:.4f}")
    print(f"平均MCC: {avg_results['mcc']:.4f} ± {std_results['mcc']:.4f}")


if __name__ == "__main__":
    # 导入pandas（用于保存结果）
    import pandas as pd
    # 导入torch_geometric的必要模块
    import torch_geometric.nn as pyg_nn
    from torch_geometric.data import Data

    # 运行主函数
    main()
