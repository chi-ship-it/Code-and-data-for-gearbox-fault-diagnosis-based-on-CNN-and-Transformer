import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io as scio
import os
from scipy import signal
from scipy.linalg import norm
from scipy.interpolate import interp1d
import pywt
import warnings
import sys
import h5py

warnings.filterwarnings('ignore')

# ================= 修复1：自动创建工作目录 =================
WORK_DIR = 'C:/Users/Administrator/Desktop/Transformer'
if not os.path.exists(WORK_DIR):
    os.makedirs(WORK_DIR)
    print(f"已创建工作目录：{WORK_DIR}")
os.chdir(WORK_DIR)  # 切换到工作目录

# 设置GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 全局变量：用于保存第一个片段的原始信号和降噪后信号（可视化用）
visualize_data = {
    'raw_signal': None,
    'ceemdan_imfs': None,
    'denoised_signal': None,
    'fft_before': None,
    'fft_after': None
}

# ---------------------- 一、数据预处理模块（CEEMDAN+自适应小波降噪） ----------------------
def emd(x, t=None, max_imf=10, stop_condition=0.05):
    """
    改进的经验模态分解(EMD)
    :param x: 输入信号
    :param t: 时间序列（可选）
    :param max_imf: 最大IMF数量
    :param stop_condition: 停止条件（标准差阈值）
    :return: IMF列表
    """
    if t is None:
        t = np.arange(len(x))
    
    x = np.array(x, dtype=np.float64)
    imfs = []
    residue = x.copy()
    n = len(x)
    
    for imf_count in range(max_imf):
        # 检查是否满足停止条件
        if np.all(np.abs(residue) < 1e-10) or len(signal.argrelextrema(residue, np.greater)[0]) < 2:
            break
            
        # 初始化当前IMF
        current_imf = residue.copy()
        n_imf = 0
        
        while True:
            n_imf += 1
            # 寻找极值点
            max_idx = signal.argrelextrema(current_imf, np.greater)[0]
            min_idx = signal.argrelextrema(current_imf, np.less)[0]
            
            # 检查极值点数量
            if len(max_idx) < 2 or len(min_idx) < 2:
                break
                
            # 构建包络线
            try:
                upper_env = interp1d(max_idx, current_imf[max_idx], kind='cubic', 
                                    bounds_error=False, fill_value=(current_imf[max_idx[0]], current_imf[max_idx[-1]]))(t)
                lower_env = interp1d(min_idx, current_imf[min_idx], kind='cubic', 
                                    bounds_error=False, fill_value=(current_imf[min_idx[0]], current_imf[min_idx[-1]]))(t)
            except:
                # 如果插值失败，使用线性插值
                upper_env = np.interp(t, max_idx, current_imf[max_idx])
                lower_env = np.interp(t, min_idx, current_imf[min_idx])
            
            # 计算局部均值
            mean_env = (upper_env + lower_env) / 2
            
            # 检查停止条件
            std = np.sum((np.abs(mean_env))**2) / np.sum(current_imf**2)
            if std < stop_condition:
                break
                
            # 更新IMF
            current_imf = current_imf - mean_env
            
        imfs.append(current_imf)
        residue = residue - current_imf
    
    # 添加余项
    imfs.append(residue)
    return np.array(imfs)

def ceemdan(x, t=None, max_imf=6, noise_strength=0.1, num_trials=30):
    """
    改进的自适应噪声集合经验模态分解(CEEMDAN)
    :param x: 输入信号
    :param t: 时间序列（可选）
    :param max_imf: 最大IMF数量
    :param noise_strength: 噪声强度（相对于信号标准差）
    :param num_trials: 试验次数
    :return: IMF列表
    """
    if t is None:
        t = np.arange(len(x))
    
    x = np.array(x, dtype=np.float64)
    N = len(x)
    imfs = np.zeros((max_imf + 1, N))
    
    # 第一轮：处理原始信号
    first_imfs = []
    for _ in range(num_trials):
        noise = noise_strength * np.std(x) * np.random.randn(N)
        noisy_x = x + noise
        imf = emd(noisy_x, t, max_imf=1)[0]  # 只取第一个IMF
        first_imfs.append(imf)
    
    imfs[0] = np.mean(first_imfs, axis=0)
    residue = x - imfs[0]
    
    # 后续轮次
    for i in range(1, max_imf):
        # 检查余项是否可分解
        if len(signal.argrelextrema(residue, np.greater)[0]) < 2:
            break
            
        noise_imfs = []
        for _ in range(num_trials):
            # 添加自适应噪声
            noise = noise_strength * np.std(residue) * np.random.randn(N)
            noisy_res = residue + noise
            imf = emd(noisy_res, t, max_imf=1)[0]
            noise_imfs.append(imf)
        
        imfs[i] = np.mean(noise_imfs, axis=0)
        residue -= imfs[i]
        
        # 检查余项是否足够小
        if np.std(residue) < 1e-6 * np.std(x):
            break
    
    imfs[i+1] = residue
    return imfs[:i+2]

def adaptive_wavelet_denoising(x, wavelet='db4', level=None):
    """
    自适应小波降噪（改进版）
    :param x: 输入信号
    :param wavelet: 小波基
    :param level: 分解层数（自动计算）
    :return: 降噪后信号
    """
    # 自动确定最大分解层数
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level) if level else max_level
    
    # 执行小波分解
    coeffs = pywt.wavedec(x, wavelet, level=level)
    cA = coeffs[0]
    cD = coeffs[1:]
    
    # 自适应阈值计算
    thresholds = []
    for i, detail in enumerate(cD):
        if len(detail) == 0:
            thresholds.append(0)
            continue
            
        # 计算噪声标准差（使用中位数绝对偏差）
        sigma = np.median(np.abs(detail)) / 0.6745
        if sigma == 0:
            thresholds.append(0)
            continue
            
        # 软阈值处理（考虑分解层的影响）
        threshold = sigma * np.sqrt(2 * np.log(len(detail))) * (1 / (2**(i/2)))
        thresholds.append(threshold)
    
    # 应用阈值并重构
    denoised_cD = []
    for detail, threshold in zip(cD, thresholds):
        if threshold == 0:
            denoised_cD.append(detail)
            continue
        denoised_detail = pywt.threshold(detail, threshold, mode='soft')
        denoised_cD.append(denoised_detail)
    
    denoised_coeffs = [cA] + denoised_cD
    denoised_x = pywt.waverec(denoised_coeffs, wavelet)
    
    # 确保长度匹配
    if len(denoised_x) > len(x):
        denoised_x = denoised_x[:len(x)]
    elif len(denoised_x) < len(x):
        denoised_x = np.pad(denoised_x, (0, len(x) - len(denoised_x)), 'constant')
    
    return denoised_x

def ceemdan_wavelet_denoising(signal_data):
    """
    对单条信号进行CEEMDAN+自适应小波降噪处理（改进版）
    :param signal_data: 原始信号
    :return: 降噪后信号
    """
    # 1. 执行CEEMDAN分解
    imfs = ceemdan(signal_data, max_imf=6, noise_strength=0.1, num_trials=30)
    
    # 保存IMF用于可视化
    if visualize_data['ceemdan_imfs'] is None and len(imfs) > 0:
        visualize_data['ceemdan_imfs'] = imfs.copy()
    
    # 2. 计算IMF与原始信号的相关系数
    correlation_threshold = 0.2  # 降低阈值以保留更多有效分量
    valid_imfs = []
    for i, imf in enumerate(imfs[:-1]):  # 排除余项
        if len(imf) == 0:
            continue
            
        # 计算相关系数
        valid_len = min(len(signal_data), len(imf))
        corr = np.corrcoef(signal_data[:valid_len], imf[:valid_len])[0, 1]
        
        # 保存第一个IMF的FFT用于可视化
        if i == 0 and visualize_data['fft_before'] is None:
            visualize_data['fft_before'] = np.abs(np.fft.fft(imf))[:len(imf)//2]
        
        if np.abs(corr) > correlation_threshold:
            valid_imfs.append(imf)
    
    # 3. 对有效IMF进行小波降噪
    denoised_imfs = []
    for i, imf in enumerate(valid_imfs):
        denoised_imf = adaptive_wavelet_denoising(imf, wavelet='db4', level=4)
        
        # 保存第一个降噪IMF的FFT用于可视化
        if i == 0 and visualize_data['fft_after'] is None:
            visualize_data['fft_after'] = np.abs(np.fft.fft(denoised_imf))[:len(denoised_imf)//2]
        
        denoised_imfs.append(denoised_imf)
    
    # 4. 重构信号
    if denoised_imfs:
        reconstructed_signal = np.sum(denoised_imfs, axis=0) + imfs[-1]  # 加上余项
    else:
        reconstructed_signal = imfs[-1]  # 如果没有有效IMF，只使用余项
    
    return reconstructed_signal

def ber(data, windowlen, buchang):
    """
    滑动窗口分段函数
    :param data: 信号数据
    :param windowlen: 窗口长度
    :param buchang: 步长
    :return: 分段列表
    """
    p = len(data)
    L = []
    max_i = p - windowlen
    
    if max_i <= 0:
        return L
    
    for i in range(0, max_i + 1, buchang):
        a = data[i:i+windowlen]          
        L.append(a)
    return L

def data_process(data, windowlen, buchang, biaoqian):
    """
    数据处理函数（滑动窗口+降噪+标准化）
    :param data: 原始数据
    :param windowlen: 窗口长度
    :param buchang: 步长
    :param biaoqian: 标签
    :return: 处理后的数据（包含标签）
    """
    # ================= 修复2：增强数据维度兼容性 =================
    # 处理标量、向量、矩阵等不同格式
    if np.isscalar(data):
        print(f"警告：标签{biaoqian}数据为标量，无法处理！")
        return np.array([])
    
    # 确保数据为一维
    data = np.squeeze(data)  # 去除多余维度
    if len(data.shape) > 1:
        # 如果是多维矩阵，取第一列（或根据实际情况修改）
        data = data[:, 0] if data.shape[1] > 0 else data.flatten()
    
    print(f"标签{biaoqian}原始数据长度：{len(data)}")
    
    # 滑动窗口分段
    data_segments = ber(data, windowlen, buchang)
    if not data_segments:
        print(f"警告：标签{biaoqian}没有生成任何数据片段（数据长度{len(data)} < 窗口长度{windowlen}）！")
        return np.array([])
    
    data_segments = np.array(data_segments)
    x, y = data_segments.shape
    print(f"标签{biaoqian}生成{x}个数据片段，每个片段长度{y}")
    
    # 降噪处理
    denoised_c = []
    print(f"正在处理标签{biaoqian}的{len(data_segments)}个数据片段...")
    for i in range(x):
        if (i + 1) % 50 == 0:
            print(f"  已处理第{i+1}/{x}个片段")
        
        raw_segment = data_segments[i, :]
        
        # 保存第一个片段用于可视化
        if visualize_data['raw_signal'] is None:
            visualize_data['raw_signal'] = raw_segment.copy()
        
        # 降噪处理
        try:
            denoised_segment = ceemdan_wavelet_denoising(raw_segment)
        except Exception as e:
            print(f"  片段{i}降噪失败: {str(e)}，使用原始信号")
            denoised_segment = raw_segment.copy()
        
        # 保存第一个降噪片段
        if visualize_data['denoised_signal'] is None:
            visualize_data['denoised_signal'] = denoised_segment.copy()
        
        # 标准化处理（改进版）
        pingjunzhi = np.mean(denoised_segment)
        c2 = denoised_segment - pingjunzhi
        c3 = np.max(np.abs(c2)) if len(c2) > 0 else 1
        
        if c3 > 0:
            c1 = c2 / c3
        else:
            c1 = c2  # 常数信号
        
        denoised_c.append(c1)
    
    denoised_c = np.array(denoised_c)
    
    # 添加标签列
    k = np.zeros((x, 1)) + biaoqian
    KK = np.hstack([denoised_c, k])
    print(f"标签{biaoqian}处理完成，输出形状：{KK.shape}")
    return KK

# ---------------------- 二、模型构建模块（卷积+Transformer） ----------------------
class PositionalEncoding(layers.Layer):
    """位置编码层（改进版）"""
    def __init__(self, d_model, max_len=5000, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len
        
        # 生成位置编码
        pe = np.zeros((max_len, d_model))
        position = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2).astype(np.float32) * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        pe = pe[np.newaxis, ...]
        self.pe = tf.convert_to_tensor(pe, dtype=tf.float32)
        self.pe.trainable = False

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pe[:, :seq_len, :]
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'max_len': self.max_len
        })
        return config

class DepthwiseSeparableFFN(layers.Layer):
    """深度可分离卷积前馈网络（改进版）"""
    def __init__(self, d_model, dff=256, dropout_rate=0.1, **kwargs):
        super(DepthwiseSeparableFFN, self).__init__(**kwargs)
        self.d_model = d_model
        self.dff = dff
        self.dropout_rate = dropout_rate
        
        # 深度可分离卷积块
        self.depthwise = layers.DepthwiseConv1D(
            kernel_size=3,
            strides=1,
            padding='same',
            depth_multiplier=2,
            activation='relu'
        )
        self.pointwise = layers.Conv1D(
            filters=dff,
            kernel_size=1,
            strides=1,
            padding='same',
            activation='relu'
        )
        self.proj = layers.Conv1D(
            filters=d_model,
            kernel_size=1,
            strides=1,
            padding='same'
        )
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)
    
    def call(self, inputs, training=False):
        # 先进行层归一化
        x = self.layer_norm(inputs)
        
        # 深度可分离卷积
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.dropout1(x, training=training)
        
        # 投影回原始维度
        x = self.proj(x)
        x = self.dropout2(x, training=training)
        
        # 残差连接
        return x + inputs
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'dff': self.dff,
            'dropout_rate': self.dropout_rate
        })
        return config

class TransformerEncoderLayer(layers.Layer):
    """修正版Transformer编码器层（解决Dropout应用问题）"""
    def __init__(self, d_model, num_heads, dff=256, dropout_rate=0.1, **kwargs):
        super(TransformerEncoderLayer, self).__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate
        
        # 内部创建FFN实例
        self.ffn = DepthwiseSeparableFFN(
            d_model=d_model,
            dff=dff,
            dropout_rate=dropout_rate
        )
        
        # 多头注意力
        self.mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )
        self.dropout = layers.Dropout(dropout_rate)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, inputs, training=False, mask=None):
        # 层归一化
        x_norm = self.layer_norm(inputs)
        
        # 多头注意力
        if mask is not None:
            attn_output = self.mha(query=x_norm, value=x_norm, key=x_norm, 
                                  mask=mask, training=training)
        else:
            attn_output = self.mha(query=x_norm, value=x_norm, key=x_norm, 
                                  training=training)
        
        # 残差连接
        out1 = attn_output + inputs
        
        # FFN处理
        out2 = self.ffn(out1, training=training)
        
        return out2
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'dff': self.dff,
            'dropout_rate': self.dropout_rate
        })
        return config

def build_model(input_length, input_dim, d_model, num_heads, num_layers, num_classes, dropout_rate):
    """构建完整模型（修正所有问题）"""
    inputs = layers.Input(shape=(input_length, input_dim))
    
    # ---------------------- 卷积特征提取部分 ----------------------
    # 第一层：温和提取特征
    x = layers.Conv1D(
        filters=16,
        kernel_size=64,
        strides=8,
        padding='same',
        activation='relu',
        name='conv1'
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)

    
    # 第二层：提取更复杂特征
    x = layers.Conv1D(
        filters=32,
        kernel_size=32,
        strides=1,
        padding='same',
        activation='relu',
        name='conv2'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)

    
    # 第三层：精细特征提取
    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        strides=1,
        padding='same',
        activation='relu',
        name='conv3'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)

    # 第四层：精细特征提取
    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        strides=1,
        padding='same',
        activation='relu',
        name='conv4'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)
    
    # 第五层：精细特征提取
    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        strides=1,
        padding='same',
        activation='relu',
        name='conv5'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)    
    # 调整通道数以匹配Transformer
    x = layers.Conv1D(filters=d_model, kernel_size=1, padding='same', name='proj_conv')(x)
    
    # ---------------------- Transformer部分 ----------------------
    # 添加位置编码
    x = PositionalEncoding(d_model, max_len=input_length//8)(x)
    
    # 堆叠Transformer层
    for i in range(num_layers):
        x = TransformerEncoderLayer(
            d_model=d_model,
            num_heads=num_heads,
            dff=2*d_model,
            dropout_rate=dropout_rate * 0.5,
            name=f'transformer_layer_{i}'
        )(x)
    
    # ---------------------- 分类头 ----------------------
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu', name='dense_1')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

# ---------------------- 三、主程序（数据预处理→模型训练→评估） ----------------------
if __name__ == "__main__":
    # 依赖检查
    try:
        import pywt
    except ImportError:
        print("请先安装PyWavelets库：pip install pywavelets")
        sys.exit()
    
    # 1. 数据加载与预处理
    print("="*50)
    print("开始数据加载...")
    
    # 定义MAT文件读取函数（兼容v7和v7.3+格式，增强容错性）
    def load_mat_data(file_path, key='DA09'):
        try:
            # 先尝试用scipy读取（适用于v7及以下）
            data = scio.loadmat(file_path)[key]
            print(f"成功用scipy读取文件：{file_path}")
            return data
        except Exception as e1:
            try:
                # 失败则用h5py读取（适用于v7.3+）
                with h5py.File(file_path, 'r') as f:
                    # 处理HDF5的键路径（可能有嵌套）
                    if key in f:
                        data = f[key][:]
                    else:
                        # 遍历所有顶层键查找
                        found = False
                        for top_key in f.keys():
                            if key in f[top_key]:
                                data = f[top_key][key][:]
                                found = True
                                break
                        if not found:
                            # 打印所有可用键，帮助用户确认正确键名
                            all_keys = []
                            for k in f.keys():
                                all_keys.append(k)
                                if isinstance(f[k], h5py.Group):
                                    all_keys.extend([f"{k}/{subk}" for subk in f[k].keys()])
                            raise KeyError(f"文件中未找到键 '{key}'，可用键：{all_keys}")
                    # 转置以匹配MATLAB原始维度（HDF5读取后通常是行列反转的）
                    data = data.T
                    print(f"成功用h5py读取文件：{file_path}")
                    return data
            except Exception as e2:
                raise Exception(f"scipy读取失败: {e1}\nh5py读取失败: {e2}")
    
    try:
        # 注意：确保MAT文件路径正确！如果文件在其他位置，请修改路径
        data1 = load_mat_data('C:/Users/Administrator/Desktop/数据/mydata5')
        data2 = load_mat_data('C:/Users/Administrator/Desktop/数据/mydata2')
        data3 = load_mat_data('C:/Users/Administrator/Desktop/数据/mydata3')
        
        # 验证数据加载结果
        for i in range(1, 4):
            data = globals()[f'data{i}']
            print(f"数据{i}形状: {data.shape}, 数据类型: {type(data)}")
        
        print("所有数据加载完成！")
    except Exception as e:
        print(f"数据加载失败：{e}")
        sys.exit()
    
    print("\n" + "="*50)
    print("数据预处理参数说明:")
    print("- 窗口长度: 1024")
    print("- 步长: 24 (标签1-5), 60 (标签6), 72 (标签7-9)")
    print("- 降噪方法: CEEMDAN + 自适应小波阈值")
    print("- 标准化: 减均值除以最大绝对值")
    print("="*50)
    
    print("\n开始数据预处理（CEEMDAN+自适应小波降噪）...")
    datasets = []
    
    # 处理每个数据集
    window_settings = {
        1: (1024, 240), 2: (1024, 240), 3: (1024, 240)
    }
    
    for label in range(1, 4):
        data = globals()[f'data{label}']
        windowlen, buchang = window_settings[label]
        
        print(f"\n处理标签 {label} (窗口长度={windowlen}, 步长={buchang})")
        processed = data_process(data, windowlen, buchang, label)
        
        if len(processed) > 0:
            datasets.append(processed)
            print(f"标签 {label} 处理成功，添加 {len(processed)} 个样本")
        else:
            print(f"警告：标签 {label} 没有有效数据")
    
    if not datasets:
        print("错误：没有有效数据可以合并！")
        sys.exit()
    
    print("\n" + "="*50)
    print("合并所有数据并划分数据集...")
    L3 = np.vstack(datasets)
    print(f"合并后总样本数: {L3.shape[0]}")
    
    # 分离特征和标签
    X = np.expand_dims(L3[:, 0:1024].astype(float), axis=2)
    Y = L3[:, 1024]
    
    # 标签编码
    encoder = LabelEncoder()
    Y_encoded = encoder.fit_transform(Y)
    Y_onehot = to_categorical(Y_encoded)
    num_classes = Y_onehot.shape[1]
    
    # 划分训练集和测试集
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y_onehot, test_size=0.3, random_state=42, stratify=Y_encoded
    )
    
    print(f"训练集形状: X_train={X_train.shape}, Y_train={Y_train.shape}")
    print(f"测试集形状: X_test={X_test.shape}, Y_test={Y_test.shape}")
    print("数据预处理完成！")
    
    # 保存预处理后的数据（保存到工作目录）
    np.savez('processed_data.npz', 
             X_train=X_train, 
             X_test=X_test, 
             Y_train=Y_train, 
             Y_test=Y_test,
             classes=encoder.classes_)
    print("预处理数据已保存为 processed_data.npz")
    
    # 2. 模型训练
    print("\n" + "="*50)
    print("模型配置参数:")
    print(f"- 输入长度: {X_train.shape[1]}")
    print(f"- 输入维度: {X_train.shape[2]}")
    print(f"- 类别数量: {num_classes}")
    print(f"- Transformer维度: 64")
    print(f"- 注意力头数: 8")
    print(f"- Transformer层数: 3")
    print(f"- Dropout率: 0.2")
    print(f"- 批量大小: 32")
    print(f"- 初始学习率: 1e-4")
    print(f"- 最大训练轮数: 150")
    print("="*50)
    
    # 超参数
    input_length = X_train.shape[1]
    input_dim = X_train.shape[2]
    d_model = 64
    num_heads = 8
    num_layers = 3
    dropout_rate = 0.2
    epochs = 300
    batch_size = 32
    learning_rate = 1e-6
    
    # 构建模型
    model = build_model(
        input_length=input_length,
        input_dim=input_dim,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )
    
    # 编译模型
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[metrics.CategoricalAccuracy(name='accuracy')]
    )
    
    # 打印模型结构
    print("\n模型结构概览:")
    model.summary()
    
    # 训练模型（去掉所有回调函数，确保训练150轮）
    print("\n" + "="*50)
    print("开始模型训练（将完整执行150轮）...")
    history = model.fit(
        X_train, Y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        shuffle=True,
        verbose=1  # 显示每轮训练进度
    )
    
    # 保存最终训练完成的模型（不是最佳模型，而是150轮后的模型）
    model.save('final_model_after_150epochs.keras')
    print(f"\n模型训练完成！最终模型已保存为 'final_model_after_150epochs.keras'")
    
    # 3. 模型评估与可视化
    print("\n" + "="*50)
    print("模型评估结果:")
    
    # 评估测试集
    test_results = model.evaluate(X_test, Y_test, verbose=0)
    print(f"测试集损失: {test_results[0]:.4f}")
    print(f"测试集准确率: {test_results[1]:.4f}")
    
    # 预测结果
    Y_pred = model.predict(X_test, verbose=0)
    Y_pred_classes = np.argmax(Y_pred, axis=1)
    Y_true_classes = np.argmax(Y_test, axis=1)
    
    # ---------------------- 绘图1：训练曲线 ----------------------
    plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
    plt.rcParams['font.size'] = 20
    plt.figure(figsize=(12, 10))
    
    # 准确率曲线
    plt.subplot(2, 1, 1)
    plt.plot(history.history['accuracy'], 'b-', label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], 'r--', label='Validation Accuracy')
    plt.axhline(y=test_results[1], color='g', linestyle='-.', 
                label=f'Test Accuracy: {test_results[1]:.4f}')
    plt.title('模型准确率', fontproperties='SimSun', fontsize=20)
    plt.ylabel('准确率', fontproperties='SimSun', fontsize=20)
    plt.xlabel('训练轮次', fontproperties='SimSun', fontsize=20)
    plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 损失曲线
    plt.subplot(2, 1, 2)
    plt.plot(history.history['loss'], 'b-', label='Training Loss')
    plt.plot(history.history['val_loss'], 'r--', label='Validation Loss')
    plt.title('模型损失', fontproperties='SimSun', fontsize=20)
    plt.ylabel('损失值', fontproperties='SimSun', fontsize=20)
    plt.xlabel('训练轮次', fontproperties='SimSun', fontsize=20)
    plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('training_curves_150epochs.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ---------------------- 绘图2：混淆矩阵 ----------------------
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(Y_true_classes, Y_pred_classes)
    class_names = [f'类别{i}' for i in range(1, num_classes+1)]
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_norm, 
        annot=cm, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'fontproperties': 'SimSun', 'fontsize': 20}
    )
    
    plt.title('混淆矩阵', fontproperties='SimSun', fontsize=20)
    plt.ylabel('真实标签', fontproperties='SimSun', fontsize=20)
    plt.xlabel('预测标签', fontproperties='SimSun', fontsize=20)
    plt.xticks(rotation=0, fontproperties='SimSun', fontsize=20)
    plt.yticks(rotation=0, fontproperties='SimSun', fontsize=20)
    plt.tight_layout()
    plt.savefig('confusion_matrix_150epochs.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印分类报告
    print("\n" + "="*50)
    print("分类报告:")
    print(classification_report(
        Y_true_classes,
        Y_pred_classes,
        target_names=class_names
    ))
    
    # ---------------------- 绘图3：降噪效果对比图 ----------------------
    if visualize_data['raw_signal'] is not None and visualize_data['denoised_signal'] is not None:
        plt.figure(figsize=(12, 10))
        
        # 原始信号 vs 降噪信号
        plt.subplot(3, 1, 1)
        plt.plot(visualize_data['raw_signal'], color='gray', alpha=0.7, label='Original Signal')
        plt.plot(visualize_data['denoised_signal'], color='red', alpha=0.9, label='Denoised Signal')
        plt.title('原始信号 vs CEEMDAN+小波降噪后信号', fontproperties='SimSun', fontsize=20)
        plt.xlabel('采样点', fontproperties='SimSun', fontsize=20)
        plt.ylabel('幅值', fontproperties='SimSun', fontsize=20)
        plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # IMF分量可视化
        if visualize_data['ceemdan_imfs'] is not None:
            plt.subplot(3, 1, 2)
            imfs = visualize_data['ceemdan_imfs']
            num_imfs = min(6, len(imfs))
            
            for i in range(num_imfs-1):
                plt.plot(imfs[i], label=f'IMF {i+1}')
            
            plt.plot(imfs[-1], 'k--', label='Residue')
            plt.title('CEEMDAN分解结果', fontproperties='SimSun', fontsize=20)
            plt.xlabel('采样点', fontproperties='SimSun', fontsize=20)
            plt.ylabel('幅值', fontproperties='SimSun', fontsize=20)
            plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 18})
            plt.grid(True, linestyle='--', alpha=0.6)
        
        # FFT频谱对比
        if visualize_data['fft_before'] is not None and visualize_data['fft_after'] is not None:
            plt.subplot(3, 1, 3)
            n = min(len(visualize_data['fft_before']), len(visualize_data['fft_after']))
            freq = np.arange(n)
            
            plt.plot(freq, visualize_data['fft_before'][:n], 'b-', alpha=0.7, label='Before Denoising (IMF1)')
            plt.plot(freq, visualize_data['fft_after'][:n], 'r--', alpha=0.9, label='After Denoising (IMF1)')
            plt.title('频谱对比 (第一IMF)', fontproperties='SimSun', fontsize=20)
            plt.xlabel('频率', fontproperties='SimSun', fontsize=20)
            plt.ylabel('幅度', fontproperties='SimSun', fontsize=20)
            plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.yscale('log')
        
        plt.tight_layout()
        plt.savefig('denoising_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    else:
        print("警告：没有获取到可用于可视化的信号数据！")
    
    print("\n" + "="*50)
    print("所有流程执行完成！")
    print(f"工作目录：{WORK_DIR}")
    print(f"最终模型（150轮后）已保存为 'final_model_after_150epochs.keras'")
    print(f"测试集准确率: {test_results[1]:.4f}")
    print("="*50)