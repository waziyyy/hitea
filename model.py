import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter


### Time2Vec Model
class CosineActivation(nn.Module):
    def __init__(self, in_features, out_features, activation="cos"):
        super(CosineActivation, self).__init__()
        self.w0 = Parameter(torch.randn(in_features, 1))
        self.b0 = Parameter(torch.randn(1))
        self.w  = Parameter(torch.randn(in_features, out_features-1))
        self.b  = Parameter(torch.randn(out_features-1))
        self.f  = torch.cos if activation == "cos" else torch.sin

    def forward(self, tau):
        v1 = self.f(torch.matmul(tau, self.w) + self.b)
        v2 = torch.matmul(tau, self.w0) + self.b0
        return torch.cat([v1, v2], 1)


class Time2Vec(nn.Module):
    def __init__(self, hidden_dim):
        super(Time2Vec, self).__init__()
        self.l = CosineActivation(1, hidden_dim)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, x):
        x = self.l(x)
        x = self.fc(x)
        return x


### Main Model, Simple_HHEA
class Simple_HHEA(nn.Module):
    def __init__(self, time_span, ent_name_emb, ent_time_emb, ent_dw_emb, use_structure=True, use_time=True, emb_size=64, structure_size=8, time_size=8, device="cuda", use_residual=False, residual_lambda=0.1, use_gated_fusion=False):
        super(Simple_HHEA, self).__init__()

        self.device = device
        self.use_structure = use_structure
        self.use_time = use_time
        self.use_residual = use_residual
        self.residual_lambda = residual_lambda
        self.use_gated_fusion = use_gated_fusion

        self.emb_size = emb_size
        self.struct_size = structure_size
        self.time_size = time_size

        linear_size_1 = self.emb_size

        if self.use_time:
            linear_size_1 += self.time_size
            # 优化：先存储在CPU，延迟加载到GPU（节省显存）
            # 时间嵌入很大，先保持在CPU可以节省显存
            if isinstance(ent_time_emb, np.ndarray):
                self.ent_time_emb = torch.from_numpy(ent_time_emb).float()  # 保持在CPU
            else:
                self.ent_time_emb = torch.tensor(ent_time_emb, dtype=torch.float32)  # 保持在CPU
            self._ent_time_emb_on_gpu = False  # 标记是否已移到GPU
            self.fc_time_0 = nn.Linear(32, 32)
            self.fc_time = nn.Linear(32, self.time_size)
            self.time2vec = Time2Vec(hidden_dim=32)
            self.time_span = time_span 
            # 优化：直接创建tensor，避免中间numpy数组
            self.time_span_index = torch.arange(self.time_span, dtype=torch.float32, device=self.device).unsqueeze(1)

        if self.use_structure:
            linear_size_1 += self.struct_size
            # 优化：延迟加载结构嵌入到GPU（节省显存）
            if isinstance(ent_dw_emb, np.ndarray):
                self.ent_dw_emb = torch.from_numpy(ent_dw_emb).float()  # 保持在CPU
            else:
                self.ent_dw_emb = torch.tensor(ent_dw_emb, dtype=torch.float32)  # 保持在CPU
            self._ent_dw_emb_on_gpu = False  # 标记是否已移到GPU
            # 需要知道嵌入维度来创建Linear层，从numpy数组获取
            if isinstance(ent_dw_emb, np.ndarray):
                dw_emb_dim = ent_dw_emb.shape[-1]
            else:
                dw_emb_dim = ent_dw_emb.shape[-1] if hasattr(ent_dw_emb, 'shape') else 64
            self.fc_dw_0 = nn.Linear(dw_emb_dim, emb_size)
            self.fc_dw = nn.Linear(emb_size, self.struct_size)
        
        # 如果使用残差连接或门控融合，需要融合层将其他特征映射到emb_size
        if self.use_residual or self.use_gated_fusion:
            # 计算需要融合的特征维度
            fusion_input_dim = 0
            if self.use_structure:
                fusion_input_dim += self.struct_size
            if self.use_time:
                fusion_input_dim += self.time_size
            if fusion_input_dim > 0:
                self.fc_fusion = nn.Linear(fusion_input_dim, emb_size)
            else:
                # 如果没有其他特征，融合层无意义，但为了兼容性保留
                self.fc_fusion = None
        else:
            # 原有逻辑：concatenation + fc_final
            self.fc_final = nn.Linear(linear_size_1, emb_size)

        # 如果使用门控融合，添加门控网络
        if self.use_gated_fusion:
            # 门控网络输入：name + structure + time（根据实际使用的特征）
            gate_input_dim = self.emb_size
            if self.use_structure:
                gate_input_dim += self.struct_size
            if self.use_time:
                gate_input_dim += self.time_size
            # 门控网络：输出单个标量（权重α）
            self.gate_network = nn.Sequential(
                nn.Linear(gate_input_dim, emb_size),
                nn.ReLU(),
                nn.Linear(emb_size, 1),
                nn.Sigmoid()  # 确保输出在[0,1]之间
            )

        # 优化：延迟加载名称嵌入到GPU（节省显存）
        if isinstance(ent_name_emb, np.ndarray):
            self.ent_name_emb = torch.from_numpy(ent_name_emb).float()  # 保持在CPU
        else:
            self.ent_name_emb = torch.tensor(ent_name_emb, dtype=torch.float32)  # 保持在CPU
        self._ent_name_emb_on_gpu = False  # 标记是否已移到GPU
        # 需要知道嵌入维度来创建Linear层
        if isinstance(ent_name_emb, np.ndarray):
            name_emb_dim = ent_name_emb.shape[-1]
        else:
            name_emb_dim = ent_name_emb.shape[-1] if hasattr(ent_name_emb, 'shape') else 64
        self.fc_name_0 = nn.Linear(name_emb_dim, emb_size)
        self.fc_name = nn.Linear(emb_size, emb_size)

        self.dropout = nn.Dropout(p=0.3)
        self.activation = nn.ReLU()

    def update_name_emb(self, new_name_emb):
        """增量更新名称嵌入（用于多语言评估）"""
        if isinstance(new_name_emb, np.ndarray):
            self.ent_name_emb = torch.from_numpy(new_name_emb).float()  # 保持在CPU
        else:
            self.ent_name_emb = torch.tensor(new_name_emb, dtype=torch.float32)  # 保持在CPU
        self._ent_name_emb_on_gpu = False  # 重置标记，下次forward时会移到GPU
    
    def get_name_feature(self):
        """获取原始name特征（用于一致性正则化）"""
        # 确保名称嵌入在GPU上
        if not self._ent_name_emb_on_gpu:
            self.ent_name_emb = self.ent_name_emb.to(self.device, non_blocking=True)
            self._ent_name_emb_on_gpu = True
        return self.fc_name(self.fc_name_0(self.dropout(self.ent_name_emb)))
    
    def get_structure_feature(self):
        """获取原始structure特征（用于动态门控相似度）"""
        if not self.use_structure:
            return None
        # 确保结构嵌入在GPU上
        if not self._ent_dw_emb_on_gpu:
            self.ent_dw_emb = self.ent_dw_emb.to(self.device, non_blocking=True)
            self._ent_dw_emb_on_gpu = True
        return self.fc_dw(self.fc_dw_0(self.dropout(self.ent_dw_emb)))

    def forward(self):
        # 延迟加载名称嵌入到GPU（只在需要时加载）
        if not self._ent_name_emb_on_gpu:
            self.ent_name_emb = self.ent_name_emb.to(self.device, non_blocking=True)
            self._ent_name_emb_on_gpu = True
        
        # 处理name特征
        ent_name_feature = self.fc_name(self.fc_name_0(self.dropout(self.ent_name_emb)))
        
        # 处理其他特征（structure和time）
        other_features = []
        if self.use_time:
            # 延迟加载时间嵌入到GPU（只在需要时加载）
            if not self._ent_time_emb_on_gpu:
                self.ent_time_emb = self.ent_time_emb.to(self.device, non_blocking=True)
                self._ent_time_emb_on_gpu = True
            time_span_feature = self.time2vec(self.time_span_index)
            ent_time_feature = torch.mm(self.ent_time_emb, time_span_feature) / self.time_span
            ent_time_feature = self.fc_time(self.fc_time_0(self.dropout(ent_time_feature)))
            other_features.append(ent_time_feature)
        
        if self.use_structure:
            # 延迟加载结构嵌入到GPU（只在需要时加载）
            if not self._ent_dw_emb_on_gpu:
                self.ent_dw_emb = self.ent_dw_emb.to(self.device, non_blocking=True)
                self._ent_dw_emb_on_gpu = True
            ent_dw_feature = self.fc_dw(self.fc_dw_0(self.dropout(self.ent_dw_emb)))
            other_features.append(ent_dw_feature)

        # 根据使用的方案进行融合
        if self.use_gated_fusion:
            # 门控融合：动态决定name和其他特征的权重
            if len(other_features) > 0 and self.fc_fusion is not None:
                # 拼接所有特征用于门控网络
                gate_input = [ent_name_feature] + other_features
                gate_input_concat = torch.cat(gate_input, dim=1)
                # 计算门控权重α
                alpha = self.gate_network(gate_input_concat)  # [num_entities, 1]
                # 融合其他特征：需要先映射到emb_size
                if len(other_features) == 1:
                    other_concat = other_features[0]
                else:
                    other_concat = torch.cat(other_features, dim=1)
                # 将其他特征映射到emb_size
                other_fused = self.fc_fusion(other_concat)
                # 门控融合：H_final = α · H_name + (1 - α) · H_others
                output_feature = alpha * ent_name_feature + (1 - alpha) * other_fused
                
                # 如果同时使用残差连接，在门控融合基础上再加残差项
                if self.use_residual:
                    # 计算残差项：λ * f_fusion(H_others)（复用已计算的other_fused）
                    output_feature = output_feature + self.residual_lambda * other_fused
            else:
                # 如果没有其他特征或融合层，直接使用name特征
                output_feature = ent_name_feature
        
        elif self.use_residual:
            # 残差连接：H_final = H_name + λ · f_fusion(H_struct, H_time)
            if len(other_features) > 0 and self.fc_fusion is not None:
                # 融合其他特征
                if len(other_features) == 1:
                    other_concat = other_features[0]
                else:
                    other_concat = torch.cat(other_features, dim=1)
                # 通过融合层映射到emb_size
                other_fused = self.fc_fusion(other_concat)
                # 残差连接
                output_feature = ent_name_feature + self.residual_lambda * other_fused
            else:
                # 如果没有其他特征或融合层，直接使用name特征
                output_feature = ent_name_feature
        
        else:
            # 原有逻辑：concatenation + fc_final
            features = [ent_name_feature] + other_features
            output_feature = torch.cat(features, dim=1)
            output_feature = self.fc_final(output_feature)
        
        return output_feature