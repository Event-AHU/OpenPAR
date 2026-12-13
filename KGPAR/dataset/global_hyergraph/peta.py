import os
import pickle
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from clip import clip
from collections import defaultdict
import random


def unified_clip_feature_extraction(
    pkl_path,
    entity_text_path,
    output_path,
    clip_model_name="ViT-L/14",
    download_root='/media/amax/',
    samples_per_attribute=10,
    random_seed=42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(random_seed)
    np.random.seed(random_seed)

    if not os.path.exists(entity_text_path):
        raise FileNotFoundError(f"文件不存在: {entity_text_path}")
    with open(entity_text_path, "r", encoding="utf-8") as f:
        text_lines = [line.strip() for line in f if line.strip()]

    if len(text_lines) != 35:
        raise ValueError(f"文本行数为 {len(text_lines)}")

    attribute_keys = [
        'head hat', 'head muffler', 'head nothing', 'head sunglasses', 'head long hair',
        'upper casual', 'upper formal', 'upper jacket', 'upper logo', 'upper plaid',
        'upper short sleeve', 'upper thin stripes', 'upper t-shirt', 'upper other', 'upper v-neck',
        'lower Casual', 'lower Formal', 'lower Jeans', 'lower Shorts', 'lower Short Skirt', 'lower Trousers',
        'shoes Leather', 'shoes Sandals', 'shoes other', 'shoes sneaker',
        'attach Backpack', 'attach Other', 'attach messenger bag', 'attach nothing', 'attach plastic bags',
        'age less 30', 'age 30 45', 'age 45 60', 'age over 60',
        'male'
    ]

    try:
        clip_model, preprocess = clip.load(clip_model_name, device=device, download_root=download_root)
        clip_model.eval()
    except Exception as e:
        print(f"CLIP加载失败: {e}")
        return None

    text_tokens = clip.tokenize(text_lines).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens).float()
    feature_dim = text_features.shape[1]
    print(f"文本特征维度: {feature_dim}")

    with open(pkl_path, "rb") as f:
        dataset = pickle.load(f)

    partition_index = 0
    train_indices = dataset.partition["train"]
    if isinstance(train_indices, list):
        train_indices = train_indices[partition_index]
    train_indices = np.asarray(train_indices, dtype=np.int64).reshape(-1)
    image_names = [dataset.image_name[i] for i in train_indices]
    labels = np.asarray(dataset.label)[train_indices]
    root = dataset.root
    print(f"数据集根目录: {root}")
    print(f"训练集图像数: {len(image_names)}, partition index: {partition_index}")

    for i in range(min(3, len(image_names))):
        test_path = os.path.join(root, image_names[i])
        print(f"测试路径[{i}]: {test_path}, 存在={os.path.exists(test_path)}")

    attribute_images = defaultdict(list)
    for i, (img_name, label) in enumerate(tqdm(zip(image_names, labels), total=len(image_names), desc="收集属性图像")):
        img_path = os.path.join(root, img_name)
        if not os.path.exists(img_path):
            continue
        for attr_idx in range(len(label)):
            if label[attr_idx] == 1:
                attribute_images[attr_idx].append(i)

    selected_indices_per_attribute = defaultdict(list)
    attribute_sample_counts = {}
    attribute_available_counts = {}

    for attr_idx in range(len(text_lines)):
        available_images = attribute_images[attr_idx]
        available_count = len(available_images)
        attribute_available_counts[attr_idx] = available_count

        if available_count <= samples_per_attribute:
            selected_indices = available_images.copy()
        else:
            selected_indices = random.sample(available_images, samples_per_attribute)
        attribute_sample_counts[attr_idx] = len(selected_indices)
        selected_indices_per_attribute[attr_idx] = selected_indices

    attribute_features_dict = {}
    attribute_image_names_dict = {}
    all_image_features_list = []
    all_image_labels_list = []
    all_image_names_list = []

    processed_count = 0
    error_count = 0

    def extract_feature(img_path):
        img = Image.open(img_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            visual_output = clip_model.visual(img_tensor.type(clip_model.dtype))
            if hasattr(visual_output, 'shape'):
                class_token = visual_output.float().squeeze(0).cpu().float()
            else:
                clip_image_features, all_class, attnmap, part_patch_tokens, part_indices_info = visual_output
                if all_class is None:
                    return None
                class_token = all_class[:, 0, :].squeeze(0).cpu().float()
        return class_token

    for attr_idx in tqdm(range(len(text_lines))):
        selected_indices = selected_indices_per_attribute[attr_idx]
        attr_key = attribute_keys[attr_idx]

        if not selected_indices:
            continue

        for img_idx in selected_indices:
            img_name = image_names[img_idx]
            label = labels[img_idx]
            img_path = os.path.join(root, img_name)

            try:
                class_token = extract_feature(img_path)
                if class_token is None:
                    print(f"  [警告] all_class为None: {img_path}")
                    error_count += 1
                    continue

                all_image_features_list.append(class_token)
                all_image_labels_list.append(torch.tensor(label, dtype=torch.float32))
                all_image_names_list.append(img_name)
                processed_count += 1

                if attr_key not in attribute_features_dict:
                    attribute_features_dict[attr_key] = []
                    attribute_image_names_dict[attr_key] = []
                attribute_features_dict[attr_key].append(class_token)
                attribute_image_names_dict[attr_key].append(img_name)

            except Exception as e:
                print(f"  [错误] {img_path}: {e}")
                error_count += 1
                continue

    print(f"\n处理完成: 成功={processed_count}, 错误={error_count}")

    if len(all_image_features_list) == 0:
        print("错误: 没有成功提取任何图像特征!")
        return None

    image_features = torch.stack(all_image_features_list)
    image_labels = torch.stack(all_image_labels_list)
    image_feature_dim = image_features.shape[1]
    print(f"图像特征维度: {image_feature_dim}")
    print(f"image_features shape: {image_features.shape}")

    for attr_key in attribute_features_dict:
        attribute_features_dict[attr_key] = torch.stack(attribute_features_dict[attr_key])

    data = {
        "features": image_features,
        "labels": image_labels,
        "text_features": text_features.cpu(),
        "image_features": image_features,
        "image_labels": image_labels,
        "image_names": all_image_names_list,
        "text_lines": text_lines,
        "attribute_features": attribute_features_dict,
        "attribute_image_names": attribute_image_names_dict,
        "attribute_keys": attribute_keys,
        "attribute_sample_counts": attribute_sample_counts,
        "attribute_available_counts": attribute_available_counts,
        "sampling_config": {
            "split": "train",
            "partition_index": partition_index,
            "samples_per_attribute": samples_per_attribute,
            "random_seed": random_seed,
        },
        "model_info": {
            "clip_model": clip_model_name,
            "image_feature_dim": image_feature_dim,
            "text_feature_dim": feature_dim,
            "num_images": len(all_image_features_list),
            "num_texts": len(text_lines)
        }
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(data, output_path)
    print(f"已保存到: {output_path}")

    print("\n各属性采样详情:")
    for attr_idx in range(len(text_lines)):
        attr_key = attribute_keys[attr_idx]
        available_count = attribute_available_counts.get(attr_idx, 0)
        sampled_count = attribute_sample_counts.get(attr_idx, 0)
        actual_count = len(attribute_features_dict.get(attr_key, []))
        print(f"  [{attr_idx:2d}] {attr_key:<30s} 可用={available_count}, 采样目标={sampled_count}, 实际={actual_count}")

    return data


if __name__ == '__main__':
    pkl_path = "/media/amax/836e911f-c5c3-4c4b-91f2-41bb8f3f5cb6/DATA/wushujuan/petapad.pkl"
    entity_text_path = '/media/amax/836e911f-c5c3-4c4b-91f2-41bb8f3f5cb6/DATA/wushujuan/KGPAR/dataset/hy/peta.txt'
    output_path = '/media/amax/836e911f-c5c3-4c4b-91f2-41bb8f3f5cb6/DATA/wushujuan/KGPAR/dataset/hy/peta_unified_clip_features_10.pt'

    result = unified_clip_feature_extraction(
        pkl_path=pkl_path,
        entity_text_path=entity_text_path,
        output_path=output_path,
        clip_model_name="ViT-L/14",
        download_root='/media/amax/836e911f-c5c3-4c4b-91f2-41bb8f3f5cb6/DATA/wushujuan/KGPAR',
        samples_per_attribute=10,
        random_seed=42,
    )
