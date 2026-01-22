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

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 设置GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 加载数据（凯斯西储大学轴承故障数据集）
data1 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata1')['DA09'] 
data2 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata2')['DA09']
data3 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata3')['DA09']
#data4 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata4')['DA09'] 
#data5 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata5')['DA09']
#data6 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata6')['DA09']
#data7 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata7')['DA09']
#data8 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata8')['DA09']
#data9 = scio.loadmat('C:/Users/Administrator/Desktop/数据/mydata9')['DA09']

# 滑动窗口分段函数
def ber(data,windowlen,buchang):
    p=len(data)
    L=list()
    q=(p-windowlen)
    for i in range(q):
        if  int(i) % int(buchang) == 0:
            a=data[i:i+windowlen]          
            L.append(a)
    return L

def data(data,windowlen,buchang,biaoqian):
    data=ber(data,windowlen,buchang)
    data=np.array(data)
    # 修复：兼容2D/3D数据维度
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
    print(k)
    print(KK.shape)
    return KK
    
yb1=data(data1,1024,24,1)
yb2=data(data2,1024,24,2)
yb3=data(data3,1024,24,3)
#yb4=data(data4,1024,24,4)
#yb5=data(data5,1024,24,5)
#yb6=data(data6,1024,60,6)
#yb7=data(data7,1024,72,7)
#yb8=data(data8,1024,72,8)
#yb9=data(data9,1024,72,9)

# 合并所有数据
L3 = np.vstack([yb1, yb2, yb3])
X = np.expand_dims(L3[:, 0:1024].astype(float), axis=2)  # 特征（添加通道维）
Y = L3[:, 1024]  # 标签

# 标签编码与独热编码
encoder = LabelEncoder()
Y_encoded = encoder.fit_transform(Y)
Y_onehot = to_categorical(Y_encoded)  # 修复：替换np_utils.to_categorical

# 划分数据集
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y_onehot, test_size=0.3, random_state=0, stratify=Y_encoded  # 添加分层抽样，保证类别分布
)

# ---------------------- Transformer核心组件（修复位置编码） ----------------------
class MultiHeadAttention(layers.Layer):
    """多头注意力机制"""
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

class TransformerEncoderLayer(layers.Layer):
    """Transformer编码器层"""
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)  # 多头注意力
        self.ffn = models.Sequential([
            layers.Dense(dff, activation='relu'),  # 前馈网络
            layers.Dense(d_model)
        ])
        
        # 层归一化
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        
    def call(self, x, training, mask=None):
        # 多头自注意力
        attn_output, _ = self.mha(x, x, x, mask)  # 自注意力：q=k=v=x
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)  # 残差连接 + 层归一化
        
        # 前馈网络
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)  # 残差连接 + 层归一化
        
        return out2

class PositionalEncoding(layers.Layer):
    """修复：将位置编码封装为Keras Layer（兼容KerasTensor）"""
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
dff = 256  # 前馈网络隐藏层维度
num_transformer_layers = 2  # Transformer编码器层数

inpt = layers.Input(shape=(1024, 1))

# 原CNN特征提取部分（保持不变）
x = layers.Dropout(0.5)(inpt)
x = layers.Conv1D(filters=16, kernel_size=64, strides=8, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=32, kernel_size=32, strides=1, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=d_model, kernel_size=3, strides=1, padding='same', activation='tanh')(x)  # 输出通道数= d_model

# ---------------------- 插入Transformer模块（修复位置编码调用） ----------------------
x = PositionalEncoding(d_model)(x)  # 使用封装后的Layer，兼容KerasTensor

# 堆叠Transformer编码器层
for _ in range(num_transformer_layers):
    x = TransformerEncoderLayer(d_model, num_heads, dff, rate=0.1)(x, training=True)

# Transformer输出聚合（全局平均池化）
x = layers.GlobalAveragePooling1D()(x)  # (batch_size, d_model)

# 原全连接层部分（保持不变）
x = layers.BatchNormalization()(x)
x = layers.Dense(100, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(60, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(3, activation='softmax')(x)  # 3分类（对应3个数据文件）

# 创建模型
model = models.Model(inputs=inpt, outputs=x)
model.summary()

# 编译模型（保持不变）
model.compile(loss='categorical_crossentropy',optimizer=optimizers.Adam(),metrics=['accuracy'])

# 训练模型（保持不变）
history = model.fit(X_train, Y_train,epochs=200,validation_data=(X_test, Y_test),batch_size=512,verbose=1)

# 保存模型（保持不变）
model_json = model.to_json()
with open('E:/赵其星Transformer/传感器9_CNN_Transformer.json', 'w') as json_file:  # 修改文件名区分
    json_file.write(model_json)
model.save_weights('E:/赵其星Transformer/传感器9_CNN_Transformer.weights.h5')
print("CNN+Transformer模型结构和权重已保存完成！")

# 绘制训练曲线（保持不变）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.figure(figsize=(12, 4))

# 损失曲线
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], '-', label='train_loss', linewidth=1.5)
plt.plot(history.history['val_loss'], ':', label='val_loss', linewidth=1.5)
plt.title('损失函数变化（CNN+Transformer）', fontsize=12)  # 新增标题标注
plt.xlabel('训练轮次', fontsize=10)
plt.ylabel('损失值', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

# 准确率曲线
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], '.', label='train_acc', linewidth=1.5)
plt.plot(history.history['val_accuracy'], 'r-', label='val_acc', linewidth=1.5)
plt.title('准确率变化（CNN+Transformer）', fontsize=12)  # 新增标题标注
plt.xlabel('训练轮次', fontsize=10)
plt.ylabel('准确率', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 输出训练历史关键数据（保持不变）
los = history.history['val_loss']
Aos = history.history['val_accuracy']
a = history.history['loss']
b = history.history['val_loss']
print(f"\n验证集最终损失：{los[-1]:.4f}")
print(f"验证集最终准确率：{Aos[-1]:.4f}")
print(f"训练集最终损失：{a[-1]:.4f}")
print(f"验证集损失序列（最后5个）：{b[-5:]}")