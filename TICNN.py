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
#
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


# 构建ResNet模型（1D）
inpt = layers.Input(shape=(1024, 1))

x = layers.Dropout(0.5)(inpt)
# 核心修复：nb_filter→filters，移除无效参数with_conv_shortcut，修正Conv1D调用格式
x = layers.Conv1D(filters=16, kernel_size=64, strides=8, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=32, kernel_size=32, strides=1, padding='same', activation='tanh')(x)
x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding='same', activation='tanh')(x)
#x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding='same', activation='tanh')(x)
#x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding='same', activation='tanh')(x)
#x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding='same', activation='tanh')(x)
#x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding='same', activation='tanh')(x)
x = layers.Flatten()(x)

# 全连接层（简化BN参数，保持功能不变）
x = layers.BatchNormalization()(x)
x = layers.Dense(100, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(60, activation='tanh')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(3, activation='softmax')(x)  # 9分类

# 创建模型
model = models.Model(inputs=inpt, outputs=x)
model.summary()

# 编译模型
model.compile(loss='categorical_crossentropy',optimizer=optimizers.Adam(),metrics=['accuracy'])

# 训练模型
history = model.fit(X_train, Y_train,epochs=200,validation_data=(X_test, Y_test),batch_size=512,verbose=1)

# 保存模型（修复路径和格式，保持原逻辑）
# 保存网络结构（json格式）
model_json = model.to_json()
with open('E:/赵其星Transformer/传感器9.json', 'w') as json_file:  # 修复文件名后缀
    json_file.write(model_json)
# 保存权重
model.save_weights('E:/赵其星Transformer/传感器9_weights.h5')  # 修复权重文件名
print("模型结构和权重已保存完成！")

# 绘制训练曲线（修复线型显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.figure(figsize=(12, 4))

# 损失曲线
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], '-', label='train_loss', linewidth=1.5)
plt.plot(history.history['val_loss'], ':', label='val_loss', linewidth=1.5)
plt.title('损失函数变化', fontsize=12)
plt.xlabel('训练轮次', fontsize=10)
plt.ylabel('损失值', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

# 准确率曲线
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], '.', label='train_acc', linewidth=1.5)
plt.plot(history.history['val_accuracy'], 'r-', label='val_acc', linewidth=1.5)
plt.title('准确率变化', fontsize=12)
plt.xlabel('训练轮次', fontsize=10)
plt.ylabel('准确率', fontsize=10)
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 输出训练历史关键数据
los = history.history['val_loss']
Aos = history.history['val_accuracy']
a = history.history['loss']
b = history.history['val_loss']  # 修复：原代码重复赋值los，此处保持原变量名
print(f"\n验证集最终损失：{los[-1]:.4f}")
print(f"验证集最终准确率：{Aos[-1]:.4f}")
print(f"训练集最终损失：{a[-1]:.4f}")
print(f"验证集损失序列（最后5个）：{b[-5:]}")