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

# 全局变量：用于保存第一个片段的原始信号（可视化用）
visualize_data = {
    'raw_signal': None
}

# ---------------------- 一、数据预处理模块（更换为指定的ber和process_data函数） ----------------------
def ber(data, windowlen, buchang):
    """
    滑动窗口分段函数（按用户指定实现）
    :param data: 信号数据（一维/多维）
    :param windowlen: 窗口长度
    :param buchang: 步长
    :return: 分段后的数组（shape: [片段数, 窗口长度, 通道数]）
    """
    p = len(data)
    L = list()
    q = (p - windowlen)  # 最大起始索引（不含）
    for i in range(q):
        if int(i) % int(buchang) == 0:
            L.append(data[i:i+windowlen])          
    return np.array(L)

def process_data(data, windowlen, buchang, biaoqian):
    """
    数据处理函数（按用户指定实现：分段+标准化）
    :param data: 原始数据
    :param windowlen: 窗口长度
    :param buchang: 步长
    :param biaoqian: 标签
    :return: 处理后的数据（包含标签，shape: [片段数, 窗口长度+1]）
    """
    # 滑动窗口分段
    data_segments = ber(data, windowlen, buchang)
    
    # 检查分段结果
    if len(data_segments) == 0:
        print(f"警告：标签{biaoqian}没有生成任何数据片段（数据长度{len(data)}，窗口长度{windowlen}，步长{buchang}）！")
        return np.array([])
    
    # 处理数据维度（确保为2D：[片段数, 窗口长度]）
    x, y = data_segments.shape[0], data_segments.shape[1]
    if len(data_segments.shape) == 3:
        # 若为3D（含通道维），取第一通道（或根据实际情况修改）
        c = data_segments[:, :, 0].reshape(x, y)
    else:
        c = data_segments.reshape(x, y)
    
    print(f"标签{biaoqian}生成{x}个数据片段，每个片段长度{y}")
    
    # 修正后的标准化处理（分步计算）
    mean_values = np.mean(c, axis=1, keepdims=True)  # 计算每行（每个片段）的均值
    centered = c - mean_values                       # 中心化处理
    abs_centered = np.abs(centered)                  # 计算绝对值
    max_values = np.max(abs_centered, axis=1, keepdims=True)  # 找每行最大绝对值
    
    # 避免除零（处理常数信号）
    max_values = np.where(max_values == 0, 1e-8, max_values)
    c_normalized = centered / max_values             # 归一化到[-1, 1]
    
    # 保存第一个片段用于可视化（取标准化后的数据）
    if visualize_data['raw_signal'] is None:
        visualize_data['raw_signal'] = c_normalized[0].copy()
    
    # 添加标签列
    k = np.full((x, 1), biaoqian)
    processed_data = np.hstack([c_normalized, k])
    print(f"标签{biaoqian}处理完成，输出形状：{processed_data.shape}")
    return processed_data

# ---------------------- 二、模型构建模块（纯CNN模型） ----------------------
def build_cnn_model(input_length, input_dim, num_classes, dropout_rate):
    """构建纯CNN模型（强化卷积特征提取）"""
    inputs = layers.Input(shape=(input_length, input_dim))
    
    # 第一层：宽卷积核提取全局特征
    x = layers.Conv1D(
        filters=16,
        kernel_size=16,
        strides=2,
        padding='same',
        activation='relu',
        name='conv1'
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)
    x = layers.Dropout(dropout_rate * 0.3)(x)
    
    # 第二层：中卷积核提取局部特征
    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        strides=1,
        padding='same',
        activation='relu',
        name='conv2'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)
    x = layers.Dropout(dropout_rate * 0.3)(x)
    
    # 第三层：窄卷积核精细提取特征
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
    x = layers.Dropout(dropout_rate * 0.3)(x)
  
   
    layers.Flatten()(x)
    # 分类头
    x = layers.Dense(100, activation='relu', name='dense_1')(x)

    x = layers.Dropout(0.7)(x)
    
    x = layers.Dense(50, activation='relu', name='dense_2')(x)

    x = layers.Dropout(0.7)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

# ---------------------- 三、主程序（数据预处理→CNN模型训练→评估） ----------------------
if __name__ == "__main__":
    # 1. 数据加载与预处理
    print("="*50)
    print("开始数据加载...")
    
    # 定义MAT文件读取函数（兼容v7和v7.3+格式）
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
        # 确保MAT文件路径正确！如果文件在其他位置，请修改路径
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
    print("- 步长: 240 (标签1-3)")
    print("- 预处理: 滑动窗口分段（用户指定ber函数） + 标准化（每行均值中心化+最大绝对值归一化）")
    print("="*50)
    
    print("\n开始数据预处理...")
    datasets = []
    
    # 处理每个数据集（修正标签循环变量错误）
    window_settings = {
        1: (1024, 24), 2: (1024, 24), 3: (1024, 24)
    }
    
    for label in range(1, 4):
        data = globals()[f'data{label}']  # 修正：原代码为data{i}，此处改为label对应的数据
        windowlen, buchang = window_settings[label]
        
        print(f"\n处理标签 {label} (窗口长度={windowlen}, 步长={buchang})")
        print(f"原始数据形状: {data.shape}")
        
        # 确保数据为一维或二维（适配ber函数）
        data = np.squeeze(data)  # 去除多余维度（如(10000,1)→(10000,)）
        if len(data.shape) > 2:
            print(f"警告：标签{label}数据维度为{len(data.shape)}D，自动展平为2D")
            data = data.reshape(-1, data.shape[-1])
        
        processed = process_data(data, windowlen, buchang, label)
        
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
    
    # 分离特征和标签（特征长度=窗口长度1024）
    X = np.expand_dims(L3[:, 0:1024].astype(float), axis=2)  # 增加通道维（适配CNN输入）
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
    
    # 保存预处理后的数据
    np.savez('processed_data_cnn_custom_process.npz', 
             X_train=X_train, 
             X_test=X_test, 
             Y_train=Y_train, 
             Y_test=Y_test,
             classes=encoder.classes_)
    print("预处理数据已保存为 processed_data_cnn_custom_process.npz")
    
    # 2. 模型训练（纯CNN）
    print("\n" + "="*50)
    print("模型配置参数（纯CNN+自定义数据处理）:")
    print(f"- 输入长度: {X_train.shape[1]}")
    print(f"- 输入维度: {X_train.shape[2]}")
    print(f"- 类别数量: {num_classes}")
    print(f"- Dropout率: 0.2")
    print(f"- 批量大小: 32")
    print(f"- 初始学习率: 1e-4")
    print(f"- 最大训练轮数: 300")
    print("="*50)
    
    # 超参数
    input_length = X_train.shape[1]
    input_dim = X_train.shape[2]
    dropout_rate = 0.2
    epochs = 300
    batch_size = 32
    learning_rate = 1e-4
    
    # 构建纯CNN模型
    model = build_cnn_model(
        input_length=input_length,
        input_dim=input_dim,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )
    
    # 编译模型
    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        ),
        loss=losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[metrics.CategoricalAccuracy(name='accuracy')]
    )
    
    # 打印模型结构
    print("\n纯CNN模型结构概览:")
    model.summary()
    
    # 训练模型
    print("\n" + "="*50)
    print("开始纯CNN模型训练（完整执行300轮）...")
    history = model.fit(
        X_train, Y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        shuffle=True,
        verbose=1  # 显示每轮训练进度
    )
    
    # 保存最终训练完成的模型
    model.save('final_model_cnn_custom_process.keras')
    print(f"\n模型训练完成！纯CNN模型已保存为 'final_model_cnn_custom_process.keras'")
    
    # 3. 模型评估与可视化
    print("\n" + "="*50)
    print("纯CNN模型评估结果（自定义数据处理）:")
    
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
    plt.title('纯CNN模型准确率（自定义数据处理）', fontproperties='SimSun', fontsize=20)
    plt.ylabel('准确率', fontproperties='SimSun', fontsize=20)
    plt.xlabel('训练轮次', fontproperties='SimSun', fontsize=20)
    plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 损失曲线
    plt.subplot(2, 1, 2)
    plt.plot(history.history['loss'], 'b-', label='Training Loss')
    plt.plot(history.history['val_loss'], 'r--', label='Validation Loss')
    plt.title('纯CNN模型损失（自定义数据处理）', fontproperties='SimSun', fontsize=20)
    plt.ylabel('损失值', fontproperties='SimSun', fontsize=20)
    plt.xlabel('训练轮次', fontproperties='SimSun', fontsize=20)
    plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('training_curves_cnn_custom_process.png', dpi=300, bbox_inches='tight')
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
    
    plt.title('纯CNN模型混淆矩阵（自定义数据处理）', fontproperties='SimSun', fontsize=20)
    plt.ylabel('真实标签', fontproperties='SimSun', fontsize=20)
    plt.xlabel('预测标签', fontproperties='SimSun', fontsize=20)
    plt.xticks(rotation=0, fontproperties='SimSun', fontsize=20)
    plt.yticks(rotation=0, fontproperties='SimSun', fontsize=20)
    plt.tight_layout()
    plt.savefig('confusion_matrix_cnn_custom_process.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印分类报告
    print("\n" + "="*50)
    print("纯CNN模型分类报告（自定义数据处理）:")
    print(classification_report(
        Y_true_classes,
        Y_pred_classes,
        target_names=class_names
    ))
    
    # ---------------------- 绘图3：原始信号可视化（标准化后） ----------------------
    if visualize_data['raw_signal'] is not None:
        plt.figure(figsize=(12, 6))
        
        # 显示标准化后的第一个片段
        plt.plot(visualize_data['raw_signal'], color='blue', alpha=0.8, label='Normalized Signal (Custom Process)')
        plt.title('标准化后信号（自定义数据处理）', fontproperties='SimSun', fontsize=20)
        plt.xlabel('采样点', fontproperties='SimSun', fontsize=20)
        plt.ylabel('标准化幅值（[-1,1]）', fontproperties='SimSun', fontsize=20)
        plt.legend(prop={'family': ['SimSun', 'Times New Roman'], 'size': 20})
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.ylim(-1.2, 1.2)  # 适配归一化范围
        
        plt.tight_layout()
        plt.savefig('normalized_signal_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
    else:
        print("警告：没有获取到可用于可视化的信号数据！")
    
    print("\n" + "="*50)
    print("所有流程执行完成！")
    print(f"工作目录：{WORK_DIR}")
    print(f"纯CNN最终模型已保存为 'final_model_cnn_custom_process.keras'")
    print(f"测试集准确率: {test_results[1]:.4f}")
    print("="*50)