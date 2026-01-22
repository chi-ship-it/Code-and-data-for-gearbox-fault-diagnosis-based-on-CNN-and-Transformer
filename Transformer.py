# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io as scio
import os
from scipy import signal
from scipy.linalg import norm
from scipy.interpolate import interp1d, CubicSpline
from scipy.stats import median_abs_deviation
import warnings
import sys
import h5py
import pywt
from numpy.lib.stride_tricks import sliding_window_view

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 设置GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ----------------------确保所有输入都是一维信号----------------------
def ensure_1d_signal(x):
    """确保输入是一维数组（处理标量、二维数组等情况）"""
    x = np.array(x)
    # 如果是标量，转为长度为1的一维数组
    if x.ndim == 0:
        return np.array([x])
    # 如果是二维数组（如形状为(1024,)或(1,1024)），展平为一维
    elif x.ndim == 2:
        return x.flatten()
    # 更高维度直接展平
    elif x.ndim > 2:
        return x.reshape(-1)
    return x

# ----------------------修复：EMD和CEEMDAN函数返回值一致性----------------------
def emd(x, max_imfs=10):
    """原生实现EMD（经验模态分解），确保返回(imfs, res)两个值"""
    x = ensure_1d_signal(x)
    x = np.array(x, dtype=np.float64)
    imfs = []
    res = x.copy()
    
    for _ in range(max_imfs):
        # 找局部极值点
        maxima = (np.r_[True, res[1:] > res[:-1]] & np.r_[res[:-1] > res[1:], True])
        minima = (np.r_[True, res[1:] < res[:-1]] & np.r_[res[:-1] < res[1:], True])
        
        # 插值得到上下包络
        t = np.arange(len(res))
        t_max = t[maxima]
        t_min = t[minima]
        
        # 确保有足够的极值点进行插值
        if len(t_max) < 2 or len(t_min) < 2:
            break
        
        # 三次样条插值
        try:
            cs_max = CubicSpline(t_max, res[maxima], bc_type='natural')
            cs_min = CubicSpline(t_min, res[minima], bc_type='natural')
            env_max = cs_max(t)
            env_min = cs_min(t)
        except:
            # 插值失败时直接跳出
            break
        
        # 计算均值包络
        m = (env_max + env_min) / 2
        # 提取IMF
        imf = res - m
        
        # 停止条件（IMF的均值接近0）
        if np.abs(np.mean(imf)) < 1e-6 * np.max(np.abs(res)):
            imfs.append(imf)
            res = m
        else:
            res = imf
    
    # 确保imfs是numpy数组（即使为空）
    imfs = np.array(imfs) if imfs else np.array([])
    return imfs, res  # 严格返回两个值

def ceemdan(x, noise_std=0.2, trials=50, max_imfs=6):
    """原生实现CEEMDAN，确保返回(imfs, res)两个值"""
    x = ensure_1d_signal(x)
    x = np.array(x, dtype=np.float64)
    N = len(x)
    imfs = []
    res = x.copy()
    
    # 处理异常情况：信号过短
    if N < 32:
        return np.array([x]), np.array([0.])
    
    try:
        # 第一步：EMD分解原始信号+噪声
        noise = noise_std * np.std(x) * np.random.randn(trials, N)
        all_imfs = []
        
        for i in range(trials):
            imf_i, _ = emd(x + noise[i], max_imfs)
            if len(imf_i) > 0:
                all_imfs.append(imf_i)
        
        # 第一个IMF：所有试验第一个IMF的均值
        if all_imfs:
            valid_imfs = [imfs_i[0] for imfs_i in all_imfs if len(imfs_i) > 0]
            if valid_imfs:
                imf1 = np.mean(valid_imfs, axis=0)
                imfs.append(imf1)
                res = x - imf1
        
        # 后续IMF：对残差+噪声进行EMD分解
        for k in range(1, max_imfs):
            if np.max(np.abs(res)) < 1e-6:
                break
            
            # 生成噪声
            noise_k = noise_std * np.std(res) * np.random.randn(trials, N)
            all_imfs_k = []
            
            for i in range(trials):
                imf_i, _ = emd(res + noise_k[i], max_imfs - k)
                if len(imf_i) > 0:
                    all_imfs_k.append(imf_i[0])
            
            if not all_imfs_k:
                break
            
            # 当前IMF：均值
            imf_k = np.mean(all_imfs_k, axis=0)
            imfs.append(imf_k)
            res -= imf_k
        
        # 确保imfs是numpy数组
        imfs = np.array(imfs) if imfs else np.array([x])
    except Exception as e:
        # 任何异常都返回默认值
        imfs = np.array([x])
        res = np.array([0.])
    
    return imfs, res  # 严格返回两个值，避免解包错误

def sample_entropy(x, m=2, r=0.2):
    """计算时间序列的样本熵，增加异常处理"""
    x = ensure_1d_signal(x)
    try:
        if len(x) < m + 1:
            return 0.0
        
        std_x = np.std(x)
        if std_x == 0:
            return 0.0
        r = r * std_x
        
        N = len(x)
        if N - m < 2 or N - (m+1) < 2:
            return 0.0
        
        embed_m = sliding_window_view(x, window_shape=m)
        embed_m1 = sliding_window_view(x, window_shape=m+1)
        
        def count_similar(embed):
            count = 0
            total = len(embed)
            for i in range(total):
                dists = np.max(np.abs(embed - embed[i]), axis=1)
                count += np.sum(dists < r) - 1
            return count / total if total > 1 else 0
        
        Cm = count_similar(embed_m)
        Cm1 = count_similar(embed_m1)
        
        if Cm == 0 or Cm1 == 0:
            return 0.0
        return -np.log(Cm1 / Cm)
    except:
        return 0.0  # 异常时返回0

# ----------------------用户提供的自适应小波降噪函数----------------------
def adaptive_wavelet_denoising(raw_signal, wavelet='db4', level=3, 
                               beta=0.1, gamma=0.5, delta=1.0, a=2.0):
    """自适应小波降噪算法实现（添加异常处理）"""
    raw_signal = ensure_1d_signal(raw_signal)
    
    try:
        # 小波分解
        if len(raw_signal) < 2**level:
            level = min(level, int(np.log2(len(raw_signal))) - 1) if len(raw_signal) >= 2 else 1
        if level < 1:
            return raw_signal
        
        cA, cD_list = pywt.wavedec(raw_signal, wavelet=wavelet, level=level)
        
        # 自适应阈值计算
        N = len(raw_signal)
        if len(cD_list) == 0:
            return raw_signal
        
        eps = np.median(np.abs(cD_list[-1])) / 0.6745
        eta_s = eps * np.sqrt(2 * np.log(N))
        
        # 相关系数计算
        reconstructed_temp = pywt.waverec([cA] + cD_list, wavelet=wavelet)
        reconstructed_temp = reconstructed_temp[:N]
        r_y = np.corrcoef(raw_signal, reconstructed_temp)[0, 1]
        
        # 细节系数中值
        all_cD = np.concatenate(cD_list)
        m_phi = np.median(np.abs(all_cD))
        
        # 自适应阈值
        f = 0.5
        eta = (1 - 0.2 * np.abs(r_y)) * eta_s * m_phi / (0.6745 * np.log(f + np.abs(r_y) + 1e-8))
        eta = max(eta, 1e-8)
        
        # 系数修正
        denoised_cD_list = []
        for cD in cD_list:
            lambda_coef = np.exp(-beta * np.power(np.abs(cD), gamma))
            abs_cD = np.abs(cD)
            mask = abs_cD >= eta
            cD_denoised = np.zeros_like(cD)
            
            term1 = lambda_coef[mask] * cD[mask]
            term2 = (1 - lambda_coef[mask] * np.sign(cD[mask]) / abs_cD[mask])
            log_term = np.log(np.power(a * (abs_cD[mask] + eta), delta))
            term3 = 2 * eta / (1 + log_term + 1e-8)
            
            cD_denoised[mask] = term1 * term2 * term3
            denoised_cD_list.append(cD_denoised)
        
        # 信号重构
        denoised_signal = pywt.waverec([cA] + denoised_cD_list, wavelet=wavelet)
        return denoised_signal[:len(raw_signal)]
    except Exception as e:
        # 异常时返回原始信号
        return raw_signal

# ----------------------核心降噪流程----------------------
def ceemdan_denoising(signal_data):
    """CEEMDAN分解+样本熵筛选+自适应小波降噪+信号重构（增强稳定性）"""
    signal_data = ensure_1d_signal(signal_data)
    try:
        # 1. CEEMDAN分解（减少试验次数提升速度和稳定性）
        imfs, res = ceemdan(signal_data, noise_std=0.05, trials=20, max_imfs=4)
        
        # 处理分解失败的情况
        if len(imfs) == 0:
            return signal_data
        
        # 2. 计算每个IMF分量的样本熵
        se_values = [sample_entropy(imf) for imf in imfs]
        
        # 3. 处理每个IMF分量
        processed_imfs = []
        for imf, se in zip(imfs, se_values):
            if se > 0 and len(imf) > 0:
                # 样本熵>0且有效时进行降噪
                denoised_imf = adaptive_wavelet_denoising(imf)
                processed_imfs.append(denoised_imf)
            elif len(imf) > 0:
                # 样本熵=0且有效时直接保留
                processed_imfs.append(imf)
        
        # 4. 信号重构（确保所有分量长度一致）
        if processed_imfs:
            # 统一所有分量的长度
            min_len = min(len(imf) for imf in processed_imfs)
            processed_imfs = [imf[:min_len] for imf in processed_imfs]
            res = res[:min_len] if len(res) > min_len else res
            reconstructed_signal = np.sum(processed_imfs, axis=0) + res
            # 确保与原信号长度一致
            return reconstructed_signal[:len(signal_data)]
        else:
            return signal_data
    except Exception as e:
        # 任何异常都返回原始信号
        return signal_data

def batch_ceemdan_denoising(signals_batch):
    """批量处理信号降噪（详细进度提示）"""
    denoised_batch = []
    batch_size = signals_batch.shape[0]
    success_count = 0
    
    print(f"开始处理 {batch_size} 个信号...")
    for i in range(batch_size):
        try:
            signal_data = signals_batch[i, :, 0].squeeze()
            denoised_signal = ceemdan_denoising(signal_data)
            denoised_signal = np.expand_dims(denoised_signal, axis=-1)
            denoised_batch.append(denoised_signal)
            success_count += 1
        except Exception as e:
            denoised_batch.append(signals_batch[i])
            print(f"第 {i+1} 个信号处理失败：{str(e)[:50]}...")
        
        # 每处理100个信号打印一次进度
        if (i + 1) % 100 == 0:
            print(f"已处理 {i+1}/{batch_size} 个信号，成功 {success_count} 个")
    
    print(f"批量处理完成：共 {batch_size} 个信号，成功处理 {success_count} 个")
    return np.array(denoised_batch)

# ----------------------新增：混淆矩阵可视化函数----------------------
def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    绘制混淆矩阵
    :param y_true: 真实标签（一维数组）
    :param y_pred: 预测标签（一维数组）
    :param class_names: 类别名称列表
    :param save_path: 保存路径（None则不保存）
    """
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['SimSun']  # 中文字体：宋体
    plt.rcParams['font.family'] = 'Times New Roman'  # 英文字体：新罗马
    plt.rcParams['font.size'] = 16
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    # 归一化（每行求和为1）
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 创建图形
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.3f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Accuracy'}
    )
    
    # 设置标签和标题
    plt.xlabel('Predicted Class', fontsize=20)
    plt.ylabel('True Class', fontsize=20)
    plt.title('Confusion Matrix', fontsize=24, fontweight='bold')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# ----------------------新增：K-means三维聚类函数----------------------
def kmeans_3d_clustering(features, true_labels, n_clusters=3, save_path=None):
    """
    K-means三维聚类（使用PCA降维）
    :param features: 特征数据（shape: [n_samples, n_features]）
    :param true_labels: 真实标签（用于颜色区分）
    :param n_clusters: 聚类数量（默认3，与分类任务一致）
    :param save_path: 保存路径（None则不保存）
    """
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['SimSun']
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 16
    
    # 数据标准化（K-means对尺度敏感）
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # PCA降维到3维（用于可视化）
    pca = PCA(n_components=3, random_state=0)
    features_3d = pca.fit_transform(features_scaled)
    
    # K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    cluster_labels = kmeans.fit_predict(features_3d)
    
    # 创建3D图形
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制聚类结果（按真实标签着色，体现聚类与真实类别的对应关系）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    markers = ['o', 's', '^']
    class_names = [f'Class {i+1}' for i in range(n_clusters)]
    
    for i in range(n_clusters):
        mask = true_labels == i
        ax.scatter(
            features_3d[mask, 0],
            features_3d[mask, 1],
            features_3d[mask, 2],
            c=colors[i],
            marker=markers[i],
            s=60,
            alpha=0.7,
            label=f'True {class_names[i]}',
            edgecolors='black',
            linewidth=0.5
        )
    
    # 绘制聚类中心
    centers = kmeans.cluster_centers_
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        c='red',
        marker='x',
        s=200,
        linewidth=3,
        label='Cluster Centers',
        alpha=0.9
    )
    
    # 设置标签和标题
    ax.set_xlabel('PCA Dimension 1', fontsize=20)
    ax.set_ylabel('PCA Dimension 2', fontsize=20)
    ax.set_zlabel('PCA Dimension 3', fontsize=20)
    ax.set_title('K-means 3D Clustering Result (PCA Reduced)', fontsize=24, fontweight='bold')
    
    # 设置刻度字体大小
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.tick_params(axis='z', labelsize=16)
    
    # 添加图例
    ax.legend(fontsize=18, loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # 输出聚类效果评估（ARI指数，越接近1越好）
    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(true_labels, cluster_labels)
    print(f"\nK-means聚类ARI指数：{ari:.4f}（越接近1表示聚类与真实类别越一致）")

# --------------------------------------------------------------------------------

# 加载数据（凯斯西储大学轴承故障数据集）
data1 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata1')['DA09'] 
data2 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata2')['DA09'] 
data3 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata3')['DA09']
data4 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata4')['DA09'] 
data5 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata5')['DA09']
#data6 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata6')['DA09']
#data7 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata7')['DA09']
#data8 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata8')['DA09']
#data9 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata9')['DA09']

# 滑动窗口分段函数
def ber(data,windowlen,buchang):
    data = ensure_1d_signal(data)
    p=len(data)
    L=list()
    if windowlen >= p:
        windowlen = p // 2
    if buchang <= 0:
        buchang = 1
    q = p - windowlen + 1
    for i in range(0, q, buchang):
        a=data[i:i+windowlen]          
        L.append(a)
    return L

def data(data,windowlen,buchang,biaoqian):
    data=ber(data,windowlen,buchang)
    data=np.array(data)
    if len(data.shape) == 2:
        x,y = data.shape
        c=data.reshape(x,y)
    else:
        x,y,z=data.shape
        c=data.reshape(x,y)
    for i in range(x):
        c1=c[i,:]
        pingjunzhi=np.mean(c1)
        c2=c1-pingjunzhi
        c3=max(abs(c2)) if max(abs(c2)) !=0 else 1e-8
        c1=c2/c3
        c[i,:]=c1
    k=np.zeros((x,1))+biaoqian
    KK=np.hstack([c,k])
    print(f"标签 {biaoqian}：生成 {x} 个样本，数据形状：{KK.shape}")
    return KK
    
yb1=data(data1,1024,24,1)
yb2=data(data2,1024,24,2)
yb3=data(data3,1024,24,3)
yb4=data(data4,1024,24,4)
yb5=data(data5,1024,24,5)
#yb6=data(data6,1024,60,6)
#yb7=data(data7,1024,72,7)
#yb8=data(data8,1024,72,8)
#yb9=data(data9,1024,72,9)

# 合并所有数据
L3 = np.vstack([yb1, yb2, yb3,yb4,yb5])
X = np.expand_dims(L3[:, 0:1024].astype(float), axis=2)
Y = L3[:, 1024]

print(f"\n数据集总样本数：{X.shape[0]}，信号长度：{X.shape[1]}，通道数：{X.shape[2]}")

# 标签编码与独热编码
encoder = LabelEncoder()
Y_encoded = encoder.fit_transform(Y)  # 原始标签（0,1,2）
Y_onehot = to_categorical(Y_encoded)

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y_onehot, test_size=0.3, random_state=0, stratify=Y_encoded
)

# 保存测试集真实标签（用于混淆矩阵和聚类）
Y_test_true = np.argmax(Y_test, axis=1)

print(f"训练集样本数：{X_train.shape[0]}，测试集样本数：{X_test.shape[0]}")

# ----------------------降噪处理----------------------
print("\n=== 开始训练集降噪 ===")
X_train_denoised = batch_ceemdan_denoising(X_train)

print("\n=== 开始测试集降噪 ===")
X_test_denoised = batch_ceemdan_denoising(X_test)

# 更新数据集
X_train = X_train_denoised
X_test = X_test_denoised

# 验证结果
print(f"\n降噪完成！")
print(f"训练集形状：{X_train.shape}，测试集形状：{X_test.shape}")
print(f"数据类型：{X_train.dtype}，数值范围：[{np.min(X_train):.6f}, {np.max(X_train):.6f}]")
# --------------------------------------------------------------------------------
# ---------------------- Transformer核心组件（全连接替换为深度可分离卷积） ----------------------
class MultiHeadAttention(layers.Layer):
    """多头注意力机制（保持不变）"""
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % self.num_heads == 0, "d_model必须能被num_heads整除"
        
        self.depth = d_model // self.num_heads
        self.wq = layers.Dense(d_model)  # 查询权重
        self.wk = layers.Dense(d_model)  # 键权重
        self.wv = layers.Dense(d_model)  # 值权重
        self.dense = layers.Dense(d_model)  # 输出投影
        
    def split_heads(self, x, batch_size):
        """将输入拆分为多个头"""
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])  # (batch_size, num_heads, seq_len, depth)
    
    def call(self, v, k, q, mask=None):
        batch_size = tf.shape(q)[0]
        
        # 线性投影 + 拆分多头
        q = self.wq(q)  # (batch_size, seq_len, d_model)
        k = self.wk(k)
        v = self.wv(v)
        q = self.split_heads(q, batch_size)  # (batch_size, num_heads, seq_len_q, depth)
        k = self.split_heads(k, batch_size)  # (batch_size, num_heads, seq_len_k, depth)
        v = self.split_heads(v, batch_size)  # (batch_size, num_heads, seq_len_v, depth)
        
        # 缩放点积注意力
        matmul_qk = tf.matmul(q, k, transpose_b=True)  # (batch_size, num_heads, seq_len_q, seq_len_k)
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)  # 遮挡位置设为极小值
        
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)  # (batch_size, num_heads, seq_len_q, seq_len_k)
        output = tf.matmul(attention_weights, v)  # (batch_size, num_heads, seq_len_q, depth)
        
        # 合并多头
        output = tf.transpose(output, perm=[0, 2, 1, 3])  # (batch_size, seq_len_q, num_heads, depth)
        output = tf.reshape(output, (batch_size, -1, self.d_model))  # (batch_size, seq_len_q, d_model)
        
        # 最终线性投影
        output = self.dense(output)
        return output, attention_weights

class DepthwiseSeparableConvFFN(layers.Layer):
    """深度可分离卷积替换全连接层（FFN）"""
    def __init__(self, d_model, dff, kernel_size=3):
        super(DepthwiseSeparableConvFFN, self).__init__()
        # 深度可分离卷积（时序信号用1D卷积）
        self.depthwise_conv = layers.DepthwiseConv1D(
            kernel_size=kernel_size,
            padding='same',  # 保持序列长度不变
            activation='relu'
        )
        self.pointwise_conv1 = layers.Conv1D(
            filters=dff,
            kernel_size=1,  # 1x1卷积升维
            activation='relu'
        )
        self.pointwise_conv2 = layers.Conv1D(
            filters=d_model,
            kernel_size=1,  # 1x1卷积降维回d_model
            activation=None
        )
        # 批归一化（提升训练稳定性）
        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.bn3 = layers.BatchNormalization()
    
    def call(self, x, training):
        # x: (batch_size, seq_len, d_model)
        x = self.depthwise_conv(x)  # (batch_size, seq_len, d_model) 深度卷积提取局部特征
        x = self.bn1(x, training=training)
        
        x = self.pointwise_conv1(x)  # (batch_size, seq_len, dff) 升维
        x = self.bn2(x, training=training)
        
        x = self.pointwise_conv2(x)  # (batch_size, seq_len, d_model) 降维
        x = self.bn3(x, training=training)
        
        return x

class TransformerEncoderLayer(layers.Layer):
    """Transformer编码器层（FFN替换为深度可分离卷积）"""
    def __init__(self, d_model, num_heads, dff, kernel_size=3, rate=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)  # 多头注意力（保持不变）
        self.ffn = DepthwiseSeparableConvFFN(d_model, dff, kernel_size)  # 深度可分离卷积FFN
        
        # 层归一化（保持不变）
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout（保持不变）
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        
    def call(self, x, training, mask=None):
        # 多头自注意力（保持不变）
        attn_output, _ = self.mha(x, x, x, mask)  # 自注意力：q=k=v=x
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)  # 残差连接 + 层归一化
        
        # 深度可分离卷积FFN（替换原全连接FFN）
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)  # 残差连接 + 层归一化
        
        return out2

class PositionalEncoding(layers.Layer):
    """位置编码（保持不变）"""
    def __init__(self, d_model):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        
    def build(self, input_shape):
        seq_len = input_shape[1]  # 从输入形状中获取序列长度
        depth = self.d_model // 2
        
        # 预计算位置编码（仅在build时计算一次）
        positions = np.arange(seq_len)[:, np.newaxis]  # (seq_len, 1)
        depths = np.arange(depth)[np.newaxis, :] / depth  # (1, depth)
        
        angle_rates = 1 / (10000 ** depths)  # (1, depth)
        angle_rads = positions * angle_rates  # (seq_len, depth)
        
        pos_encoding = np.concatenate(
            [np.sin(angle_rads), np.cos(angle_rads)], axis=-1
        )
        
        # 若d_model为奇数，补一个零
        if self.d_model % 2:
            pos_encoding = np.concatenate(
                [pos_encoding, np.zeros((seq_len, 1))], axis=-1
            )
        
        self.pos_encoding = tf.cast(pos_encoding, dtype=tf.float32)
        super(PositionalEncoding, self).build(input_shape)
    
    def call(self, x):
        # x: (batch_size, seq_len, d_model)
        return x + self.pos_encoding  # 直接添加位置编码

# ---------------------- 构建CNN+Transformer混合模型（保持原结构） ----------------------
# Transformer超参数（可调整）
d_model = 64  # 模型维度（需与CNN输出通道数一致）
num_heads = 8  # 多头注意力头数
dff = 256  # 深度可分离卷积FFN的隐藏层维度
num_transformer_layers = 2  # Transformer编码器层数
kernel_size = 3  # 深度可分离卷积的核大小（时序信号推荐3/5/7）

inpt = layers.Input(shape=(1024, 1))

# 原CNN特征提取部分（保持不变）
x = layers.Dropout(0.5)(inpt)
x = layers.Conv1D(filters=16, kernel_size=64, strides=8, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=32, kernel_size=32, strides=1, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=d_model, kernel_size=3, strides=1, padding='same', activation='tanh')(x)  # 输出通道数= d_model

# Transformer模块（使用修改后的编码器层）
x = PositionalEncoding(d_model)(x)  # 位置编码（保持不变）

# 堆叠Transformer编码器层（使用深度可分离卷积FFN）
for _ in range(num_transformer_layers):
    x = TransformerEncoderLayer(
        d_model=d_model,
        num_heads=num_heads,
        dff=dff,
        kernel_size=kernel_size,
        rate=0.1
    )(x, training=True)

# Transformer输出聚合（全局平均池化，保持不变）
x = layers.GlobalAveragePooling1D()(x)  # (batch_size, d_model)

# 原全连接层部分（保持不变，这是最终分类头，非Transformer内部FFN）
x = layers.BatchNormalization()(x)
x = layers.Dense(100, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(60, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(5, activation='softmax')(x)  # 3分类（对应3个数据文件）

# 创建模型
model = models.Model(inputs=inpt, outputs=x)
model.summary()

# 编译模型（保持不变）
model.compile(loss='categorical_crossentropy',optimizer=optimizers.Adam(),metrics=['accuracy'])

# 训练模型（保持不变）
history = model.fit(X_train, Y_train,epochs=200,validation_data=(X_test, Y_test),batch_size=512,verbose=1)

# 保存模型（保持不变，修改文件名区分深度可分离卷积版本）
model_json = model.to_json()
with open('E:/赵其星Transformer/传感器9_CNN_Transformer_DepthwiseConv.json', 'w') as json_file:
    json_file.write(model_json)
model.save_weights('E:/赵其星Transformer/传感器9_CNN_Transformer_DepthwiseConv.weights.h5')
print("CNN+Transformer（深度可分离卷积版）模型结构和权重已保存完成！")

# ---------------------- 模型预测（用于混淆矩阵和聚类） ----------------------
# 测试集预测
Y_pred = model.predict(X_test, verbose=1)
Y_pred = np.argmax(Y_pred, axis=1)  # 转换为类别标签

# ---------------------- 1. 绘制训练曲线 ----------------------
plt.rcParams['font.sans-serif'] = ['SimSun']  # 中文字体：宋体
plt.rcParams['font.family'] = 'Times New Roman'  # 英文字体：新罗马
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置图片大小为12×10
plt.figure(figsize=(12, 10))

# 创建双y轴
ax1 = plt.gca()  # 主y轴（损失）
ax2 = ax1.twinx()  # 次y轴（准确率）

# 绘制损失曲线（主y轴）
line1 = ax1.plot(history.history['loss'], '-', label='train_loss', linewidth=2.0, color='#1f77b4')
line2 = ax1.plot(history.history['val_loss'], ':', label='val_loss', linewidth=2.0, color='#ff7f0e')

# 绘制准确率曲线（次y轴）
line3 = ax2.plot(history.history['accuracy'], '.--', label='train_acc', linewidth=2.0, color='#2ca02c', markersize=6)
line4 = ax2.plot(history.history['val_accuracy'], 'r-', label='val_acc', linewidth=2.0, color='#d62728')

# 设置字体大小（所有文本统一22号）
plt.title('Training Loss and Accuracy Curves', fontsize=22, fontweight='bold')
ax1.set_xlabel('Training Epochs', fontsize=22)
ax1.set_ylabel('Loss', fontsize=22, color='#1f77b4')
ax2.set_ylabel('Accuracy', fontsize=22, color='#2ca02c')

# 轴刻度
ax1.tick_params(axis='x', labelsize=22)
ax1.tick_params(axis='y', labelsize=22, colors='#1f77b4')
ax2.tick_params(axis='y', labelsize=22, colors='#2ca02c')

# 图例
lines = line1 + line2 + line3 + line4
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper right', fontsize=22, framealpha=0.8)

# 网格
ax1.grid(alpha=0.3, linestyle='--', linewidth=1.0)

plt.tight_layout()
plt.show()

# ---------------------- 2. 绘制混淆矩阵 ----------------------
class_names = ['Class 1', 'Class 2', 'Class 3','Class 4','Class 5']  # 类别名称（可根据实际情况修改）
plot_confusion_matrix(
    y_true=Y_test_true,
    y_pred=Y_pred,
    class_names=class_names,
    save_path='E:/赵其星Transformer/confusion_matrix.png'
)

# 输出分类报告
print("\n分类报告：")
print(classification_report(Y_test_true, Y_pred, target_names=class_names, digits=4))

# ---------------------- 3. K-means三维聚类 ----------------------
# 提取模型中间特征（GlobalAveragePooling1D输出的特征）
feature_extractor = models.Model(
    inputs=model.input,
    outputs=model.get_layer('global_average_pooling1d').output  # 中间特征层
)
# 提取测试集特征（用于聚类）
test_features = feature_extractor.predict(X_test, verbose=1)

# 执行K-means三维聚类
kmeans_3d_clustering(
    features=test_features,
    true_labels=Y_test_true,
    n_clusters=3,
    save_path='E:/赵其星Transformer/kmeans_3d_clustering.png'
)

# ---------------------- 输出训练历史关键数据 ----------------------
los = history.history['val_loss']
Aos = history.history['val_accuracy']
a = history.history['loss']
b = history.history['val_loss']
print(f"\n验证集最终损失：{los[-1]:.4f}")
print(f"验证集最终准确率：{Aos[-1]:.4f}")
print(f"训练集最终损失：{a[-1]:.4f}")
print(f"验证集损失序列（最后5个）：{[round(num, 4) for num in b[-5:]]}")