import os
import pickle
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
from torchvision import transforms
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
# Match the visual-prompt configuration used by the MSP60K checkpoint.
sys.argv = [
    sys.argv[0], "MSP60K", "--use_div", "--use_vismask", "--use_GL",
    "--use_textprompt", "--use_mm_former", "--mm_layers", "1",
    "--div_num", "4", "--overlap_row", "2", "--text_prompt", "3",
    "--vis_prompt", "50", "--vis_depth", "24",
]
from clip import clip
from collections import defaultdict
import random
import cv2

HY_DIR = os.path.dirname(os.path.abspath(__file__))
KGPAR_DIR = os.path.dirname(os.path.dirname(HY_DIR))
WORKSPACE_DIR = os.path.dirname(KGPAR_DIR)

def unified_clip_feature_extraction(
    pkl_path,
    entity_text_path,
    output_path,
    clip_model_name="ViT-L/14",
    download_root=None,
    samples_per_attribute=10,
    random_seed=42,
    blur_threshold=50.0,
    enable_blur_detection=True,
    split="train",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if download_root is None:
        download_root = KGPAR_DIR
    
    random.seed(random_seed)
    np.random.seed(random_seed)

    if not os.path.exists(entity_text_path):
        raise FileNotFoundError(f"文件不存在: {entity_text_path}")
    with open(entity_text_path, "r", encoding="utf-8") as f:
        text_lines = [line.strip() for line in f if line.strip()]
    
    if len(text_lines) != 57:
        raise ValueError(f"文本行数为 {len(text_lines)}")

    attribute_keys = [
        'Female', 'Child', 'Adult', 'Elderly', 'Fat', 'Normal', 'Thin',
       'Bald', 'Long hair', 'Black hair', 'Hat', 'Glasses', 'Mask',
       'Helmet', 'Scarf', 'Gloves', 'Front', 'Back', 'Side',
       'Short sleeves', 'Long sleeves', 'Shirt', 'Jacket', 'Suit', 'Vest',
       'Cotton-padded coat', 'Coat', 'Graduation gown', 'Chef uniform',
       'Trousers', 'Shorts', 'Jeans', 'Long skirt', 'Short skirt',
       'Dress', 'Leather shoes', 'Casual shoes', 'Boots', 'Sandals',
       'Other shoes', 'Backpack', 'Shoulder bag', 'Handbag',
       'Plastic bag', 'Paper bag', 'Suitcase', 'Others',
       'Making a phone call', 'Smoking', 'Hands behind back',
       'Arms crossed', 'Walking', 'Running', 'Standing',
       'Riding a bicycle', 'Riding an scooter', 'Riding a skateboard'
    ]

    try:
        clip_model, preprocess = clip.load(clip_model_name, device=device, download_root=download_root)
        clip_model.eval()
    except Exception as e:
        raise RuntimeError(f"Failed to load CLIP model from {download_root}") from e

    text_tokens = clip.tokenize(text_lines).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens).float()
    feature_dim = text_features.shape[1]

    with open(pkl_path, "rb") as f:
        dataset = pickle.load(f)

    if split not in dataset.partition:
        raise ValueError(f"Split {split!r} is missing from {pkl_path}")
    split_indices = np.asarray(dataset.partition[split], dtype=np.int64).reshape(-1)
    image_names = [dataset.image_name[i] for i in split_indices]
    labels = np.asarray(dataset.label)[split_indices]
    root = dataset.root
    if not os.path.isdir(root):
        root = os.path.join(WORKSPACE_DIR, "MSP60K", "SUBMIT", "degrade_images")
    if not os.path.isdir(root):
        raise FileNotFoundError(f"MSP60K image directory does not exist: {root}")
    print(f"Sampling {split} split: {len(image_names)} images from {root}")

    attribute_images = defaultdict(list)
    
    for i, (img_name, label) in enumerate(tqdm(zip(image_names, labels), total=len(image_names))):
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
        
        if available_count == 0:
            selected_indices = []
            attribute_sample_counts[attr_idx] = 0
        elif available_count < samples_per_attribute:
            selected_indices = random.choices(available_images, k=samples_per_attribute)
            attribute_sample_counts[attr_idx] = samples_per_attribute
        elif available_count == samples_per_attribute:
            selected_indices = available_images.copy()
            attribute_sample_counts[attr_idx] = available_count
        else:
            selected_indices = random.sample(available_images, samples_per_attribute)
            attribute_sample_counts[attr_idx] = samples_per_attribute     
        selected_indices_per_attribute[attr_idx] = selected_indices

    attribute_features_dict = {}
    attribute_image_names_dict = {}
    all_image_features_list = []
    all_image_labels_list = []
    all_image_names_list = []
    
    processed_count = 0
    error_count = 0
    blur_rejected_count = 0
    image_replace_count = 0
    error_examples = []

    for attr_idx in tqdm(range(len(text_lines))):
        selected_indices = selected_indices_per_attribute[attr_idx]
        available_images = attribute_images[attr_idx]
        attr_key = attribute_keys[attr_idx]
        
        if not selected_indices:
            continue

        if len(available_images) <= samples_per_attribute:
            for img_idx in selected_indices:
                img_name = image_names[img_idx]
                label = labels[img_idx]
                img_path = os.path.join(root, img_name)
                
                try:
                    img = Image.open(img_path).convert("RGB")
                    img_tensor = preprocess(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        visual_output = clip_model.visual(img_tensor.type(clip_model.dtype))
                        
                        if hasattr(visual_output, 'shape'):
                            image_features = visual_output.float()
                            class_token = image_features.squeeze(0).cpu().float()
                        else:
                            clip_image_features, all_class, attnmap, part_patch_tokens, part_indices_info = visual_output
                            if all_class is None:
                                error_count += 1
                                continue
                            class_token = all_class[:, 0, :].squeeze(0).cpu().float()
                        
                        if class_token.shape[0] != feature_dim:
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
                    error_count += 1
                    if len(error_examples) < 5:
                        error_examples.append(f"{img_name}: {type(e).__name__}: {e}")
                    continue
        
        else:
            processed_images = set()
            current_processed = 0
            
            for img_idx in selected_indices:
                if current_processed >= samples_per_attribute:
                    break
                    
                img_name = image_names[img_idx]
                label = labels[img_idx]
                img_path = os.path.join(root, img_name)
                
                try:
                    skip_due_to_blur = False
                    if enable_blur_detection:
                        try:
                            img_cv = cv2.imread(img_path)
                            if img_cv is not None:
                                gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                                blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()
                                
                                if blur_value < blur_threshold:
                                    skip_due_to_blur = True
                        except:
                            pass
                    
                    if skip_due_to_blur:
                        blur_rejected_count += 1
                        found_replacement = False
                        for alt_idx in available_images:
                            if alt_idx not in processed_images and alt_idx not in selected_indices:
                                alt_img_name = image_names[alt_idx]
                                alt_img_path = os.path.join(root, alt_img_name)

                                alt_blur = False
                                if enable_blur_detection:
                                    try:
                                        alt_img_cv = cv2.imread(alt_img_path)
                                        if alt_img_cv is not None:
                                            alt_gray = cv2.cvtColor(alt_img_cv, cv2.COLOR_BGR2GRAY)
                                            alt_blur_value = cv2.Laplacian(alt_gray, cv2.CV_64F).var()
                                            if alt_blur_value < blur_threshold:
                                                alt_blur = True
                                    except:
                                        pass
                                
                                if not alt_blur:
                                    img_idx = alt_idx
                                    img_name = alt_img_name
                                    img_path = alt_img_path
                                    found_replacement = True
                                    image_replace_count += 1
                                    break
                        
                        if not found_replacement:
                            continue

                    img = Image.open(img_path).convert("RGB")
                    img_tensor = preprocess(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        visual_output = clip_model.visual(img_tensor.type(clip_model.dtype))
                        
                        if hasattr(visual_output, 'shape'):
                            image_features = visual_output.float()
                            class_token = image_features.squeeze(0).cpu().float()
                        else:
                            clip_image_features, all_class, attnmap, part_patch_tokens, part_indices_info = visual_output
                            if all_class is None:
                                error_count += 1
                                continue
                            class_token = all_class[:, 0, :].squeeze(0).cpu().float()
                        
                        if class_token.shape[0] != feature_dim:
                            error_count += 1
                            continue
                        
                        all_image_features_list.append(class_token)
                        all_image_labels_list.append(torch.tensor(label, dtype=torch.float32))
                        all_image_names_list.append(img_name)
                        processed_count += 1
                        current_processed += 1
                        processed_images.add(img_idx)

                        if attr_key not in attribute_features_dict:
                            attribute_features_dict[attr_key] = []
                            attribute_image_names_dict[attr_key] = []
                        attribute_features_dict[attr_key].append(class_token)
                        attribute_image_names_dict[attr_key].append(img_name)

                except Exception as e:
                    error_count += 1
                    if len(error_examples) < 5:
                        error_examples.append(f"{img_name}: {type(e).__name__}: {e}")
                    continue

    if len(all_image_features_list) == 0:
        raise RuntimeError(
            "No image features were extracted. "
            f"Errors: {error_count}, blur-rejected: {blur_rejected_count}. "
            f"Examples: {error_examples}"
        )

    image_features = torch.stack(all_image_features_list)
    image_labels = torch.stack(all_image_labels_list)

    for attr_key in attribute_features_dict:
        attribute_features_dict[attr_key] = torch.stack(attribute_features_dict[attr_key])

    all_features = torch.cat([image_features, text_features.cpu()], dim=0)
    diag_labels = torch.eye(len(text_lines), dtype=torch.float32)
    all_labels = torch.cat([image_labels, diag_labels], dim=0)

    data = {
        "features": all_features,
        "labels": all_labels,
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
            "split": split,
            "samples_per_attribute": samples_per_attribute,
            "random_seed": random_seed,
            "blur_threshold": blur_threshold,
            "enable_blur_detection": enable_blur_detection
        },
        "model_info": {
            "clip_model": clip_model_name,
            "feature_dim": feature_dim,
            "num_images": len(all_image_features_list),
            "num_texts": len(text_lines)
        }
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(data, output_path)
    print(
        f"Saved features {tuple(all_features.shape)} to {output_path}. "
        f"Processed images: {processed_count}, errors: {error_count}, "
        f"blur-rejected: {blur_rejected_count}, replacements: {image_replace_count}."
    )

    for attr_idx in range(len(text_lines)):
        attr_key = attribute_keys[attr_idx]
        available_count = attribute_available_counts.get(attr_idx, 0)
        sampled_count = attribute_sample_counts.get(attr_idx, 0)
        actual_count = len(attribute_features_dict.get(attr_key, []))
    
    return data


if __name__ == "__main__":
    pkl_path = os.path.join(
        WORKSPACE_DIR, "MSP60K", "SUBMIT", "dataset_random.pkl"
    )
    entity_text_path = os.path.join(HY_DIR, "msp60k.txt")
    output_path = os.path.join(HY_DIR, "msp60k_unified_clip_features_10.pt")

    result = unified_clip_feature_extraction(
        pkl_path=pkl_path,
        entity_text_path=entity_text_path,
        output_path=output_path,
        clip_model_name="ViT-L/14",
        download_root=KGPAR_DIR,
        samples_per_attribute=10,
        random_seed=42,
        blur_threshold=100.0,
        enable_blur_detection=True,
        split="train",
    )
