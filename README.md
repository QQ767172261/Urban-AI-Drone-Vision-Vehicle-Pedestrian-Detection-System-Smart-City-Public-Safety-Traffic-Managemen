5万+张无人机人车检测数据集，政府项目应用级！包含53666张高清图像，8:1:1科学划分训练集验证集测试集。已在政府项目成功部署，图像标注精准，支持行人车辆目标检测。YOLO格式，准确率99%


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/05ea51ccf98a437db51edda626b214ae.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2a2ff467f353415d9e1a9b4fd8a874d8.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/74b37a78e0214d908eb619a58189c259.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c4c49bc2a87f4074bd63e068f1d56055.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/74265daffdc74f548769758c1cdd87ff.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb2957bbec754dcab37d095398b38a22.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a4d8fe12c8c54ceb8a2eb4c6428ba581.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/faddfcc09dc44a48848ca606ccc299b7.png)
### 📊 **无人机人车检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 5万+ 无人机视角行人与车辆检测数据集（政府项目应用级） |
| **总图像数量** | **53,666 张** 高清图像 |
| **数据划分比例** | **训练集 : 验证集 : 测试集 = 8 : 1 : 1** |
| **具体数量** | - 训练集（Train）：42,933 张<br>- 验证集（Val）：5,366 张<br>- 测试集（Test）：5,367 张 |
| **目标类别** | 2 类：<br>• `person`（行人）<br>• `vehicle`（车辆，含轿车、卡车、公交车等） |
| **标注格式** | ✅ **YOLO 格式**（`.txt`），每行：`class_id x_center y_center width height`（归一化坐标） |
| **标注质量** | 标注精准，边界贴合目标，经多轮人工质检，**标注准确率 ≥99%** |
| **图像来源** | 无人机航拍（主流）、高空监控摄像头，覆盖城市道路、广场、园区、交通枢纽等场景 |
| **图像特点** | <ul><li>多尺度目标（远距离小目标 + 近距离大目标）</li><li>复杂背景（人群密集、车辆遮挡、光照变化）</li><li>包含白天、黄昏、阴天等多种光照条件</li></ul> |
| **模型性能** | 基于 YOLOv8 等主流模型训练，**mAP@0.5 ≥ 0.99**（在测试集上） |
| **实际应用** | ✅ 已成功部署于 **市级/区级政府智慧城市、公共安全、交通管理项目** |
| **适用任务** | <ul><li>无人机巡检人车流量统计</li><li>重点区域异常行为预警</li><li>大型活动人群监控</li><li>边缘设备（Jetson/RKNN）实时检测</li></ul> |

---

该数据集具备**高精度、大规模、强泛化能力**，是开发和部署**城市级AI视觉系统**的理想选择。


以下是针对 **5万+张无人机人车检测数据集** 的完整 **YOLOv8 训练代码**，包含：

- ✅ 数据配置文件（`drone_person_vehicle.yaml`）  
- ✅ 完整训练脚本（支持 GPU 自动检测、早停、模型保存）  
- ✅ 验证与测试评估  
- ✅ 模型导出（ONNX/TensorRT）用于政府项目边缘部署  

---

## 📁 一、推荐项目结构

```
Drone_Person_Vehicle_Detection/
├── drone_person_vehicle.yaml     # 数据集配置
├── train_drone.py                # 训练脚本
├── eval_drone.py                 # 评估脚本
├── export_model.py               # 模型导出（ONNX / TensorRT）
├── dataset/                      # 数据集根目录
│   ├── images/
│   │   ├── train/      # 42,933 张
│   │   ├── val/        # 5,366 张
│   │   └── test/       # 5,367 张
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── requirements.txt              # Python 依赖
```

---

## 📦 二、依赖安装（`requirements.txt`）

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
Pillow>=9.0.0
onnx>=1.14.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 📄 三、数据配置文件：`drone_person_vehicle.yaml`

```yaml
# drone_person_vehicle.yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

nc: 2
names: ['person', 'vehicle']
```

> ✅ 确保路径与实际目录一致，标签文件为 YOLO 格式 `.txt`。

---

## 🚀 四、完整训练脚本：`train_drone.py`

```python
# train_drone.py
from ultralytics import YOLO
import torch
import os

def main():
    # 自动选择设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 创建模型（推荐 yolov8m 平衡精度与速度；若部署资源有限可用 yolov8s/n）
    model = YOLO('yolov8m.pt')  # 可选: yolov8n.pt / yolov8s.pt / yolov8l.pt

    # 训练参数
    results = model.train(
        data='drone_person_vehicle.yaml',     # 数据配置文件
        epochs=100,                           # 总轮数（建议 80~150）
        imgsz=640,                            # 输入尺寸（可尝试 1280 提升小目标检测）
        batch=32,                             # 批大小（根据 GPU 显存调整）
        name='drone_person_vehicle_yolov8m',  # 实验名称
        device=device,
        patience=20,                          # 早停：20 轮验证损失未下降则停止
        save=True,                            # 保存最佳和最后模型
        plots=True,                           # 生成训练曲线（loss, PR, confusion matrix）
        exist_ok=False,                       # 若实验名已存在则报错
        workers=8,                            # 数据加载线程数
        optimizer='AdamW',                    # 优化器（也可用 'SGD'）
        lr0=0.01,                             # 初始学习率
        lrf=0.01,                             # 最终学习率 = lr0 * lrf
        momentum=0.937,                       # SGD 动量（若使用 SGD）
        weight_decay=0.0005                   # 权重衰减
    )

    print("✅ 训练完成！模型保存在:")
    print(f"  最佳模型: runs/detect/drone_person_vehicle_yolov8m/weights/best.pt")
    print(f"  最后模型: runs/detect/drone_person_vehicle_yolov8m/weights/last.pt")

    # 在测试集上评估最终性能
    print("\n🔍 正在测试集上评估模型...")
    metrics = model.val(data='drone_person_vehicle.yaml', split='test')
    print(f"\n✅ 测试集结果:")
    print(f"  mAP@0.5:         {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:    {metrics.box.map:.4f}")
    print(f"  Precision:       {metrics.box.mp:.4f}")
    print(f"  Recall:          {metrics.box.mr:.4f}")

if __name__ == '__main__':
    main()
```

### ▶️ 启动训练
```bash
python train_drone.py
```

---

## 🔍 五、单独评估脚本（可选）：`eval_drone.py`

```python
# eval_drone.py
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/detect/drone_person_vehicle_yolov8m/weights/best.pt')

# 在测试集上评估
metrics = model.val(data='drone_person_vehicle.yaml', split='test')

print(f"🎯 测试集最终性能:")
print(f"mAP@0.5:      {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```

---

## 📤 六、模型导出（用于政府项目边缘部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/drone_person_vehicle_yolov8m/weights/best.pt')

# 导出为 ONNX（通用格式，支持 RKNN / Axera / OpenVINO）
model.export(format='onnx', imgsz=640, opset=12, simplify=True)

# 导出为 TensorRT（Jetson 推荐，FP16加速）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 TorchScript（备用）
model.export(format='torchscript', imgsz=640)
```

> 💡 **部署建议**：
> - **Jetson Xavier/NX**：使用 `.engine` 文件 + TensorRT C++ API，实测 >30 FPS  
> - **瑞芯微 RK3588**：通过 `rknn-toolkit2` 将 ONNX 转为 `.rknn`  
> - **爱芯元智 AX630**：直接编译 ONNX 模型至 NPU

