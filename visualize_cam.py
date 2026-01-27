import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from modeling.baseline import BaselineAMGN
import torch.nn.functional as F

# --- 配置 ---
CONFIG = {  #0005_c2_f0046985.jpg
    'img_path': '/home/deeplearn1ng/PyCharmMiscProject/DataSets/DukeMTMC-reID/query/0005_c2_f0046985.jpg',  # 替换为你要测试的图片
    'model_path': '/home/deeplearn1ng/PyCharmMiscProject/3ReID_AMGN_BS/logs/Remark_4/best_model_rank1.pth',
    'num_classes': 751,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


def visualize_attention_mask():
    # 1. 加载模型
    print(f"Loading model from {CONFIG['model_path']}...")
    model = BaselineAMGN(num_classes=CONFIG['num_classes'], last_stride=1)
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
    model.to(CONFIG['device'])
    model.eval()

    # 2. 预处理图片
    transform = transforms.Compose([
        transforms.Resize((384, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raw_img = Image.open(CONFIG['img_path']).convert('RGB')
    input_tensor = transform(raw_img).unsqueeze(0).to(CONFIG['device'])

    # 3. Hook 获取 Attention Mask
    # 我们需要获取 model.head.sa 输出的 mask (forward 返回值的第二个元素)
    mask_container = []

    def hook_fn(module, input, output):
        # output 是 (x_attended, mask)
        # mask shape: [B, 1, H, W]
        generated_mask = output[1]
        mask_container.append(generated_mask.detach().cpu())

    # 注册 Hook 到 SpatialAttention 模块
    handle = model.head.sa.register_forward_hook(hook_fn)

    # 4. 前向传播
    with torch.no_grad():
        model(input_tensor)

    handle.remove()  # 移除 Hook

    if not mask_container:
        print("Error: Hook failed to capture mask.")
        return

    # 5. 处理 Mask
    # 取出第一个 batch 的 mask, shape [1, 384//16, 128//16] -> [24, 8] (取决于ResNet stride)
    att_mask = mask_container[0][0, 0]

    # 归一化 mask 到 0-1 (虽然 sigmoid 已经是 0-1，但为了显示对比度可以拉伸一下)
    att_mask = (att_mask - att_mask.min()) / (att_mask.max() - att_mask.min())
    att_mask = att_mask.numpy()

    # 调整大小回原图尺寸
    att_mask_resized = cv2.resize(att_mask, (128, 384))

    # 6. 可视化绘制
    plt.figure(figsize=(10, 5))

    # (1) 原图
    plt.subplot(1, 3, 1)
    plt.imshow(raw_img.resize((128, 384)))
    plt.title("Original Image")
    plt.axis('off')

    # (2) 抑制掩码 (Mask) - 越黑代表被抑制，越白代表保留
    plt.subplot(1, 3, 2)
    plt.imshow(att_mask_resized, cmap='gray')
    plt.title("Learned Suppression Mask\n(Black=Suppressed)")
    plt.axis('off')

    # (3) 抑制后的效果模拟 (原图 * Mask)
    # 将 mask 转为 3 通道叠加
    mask_3c = np.stack([att_mask_resized] * 3, axis=2)
    img_np = np.array(raw_img.resize((128, 384))) / 255.0
    suppressed_img = img_np * mask_3c

    plt.subplot(1, 3, 3)
    plt.imshow(suppressed_img)
    plt.title("Background Suppressed")
    plt.axis('off')

    save_path = './predict/mask_visualization.png'
    os.makedirs('./predict', exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Visualization saved to {save_path}")
    plt.show()


if __name__ == '__main__':
    visualize_attention_mask()