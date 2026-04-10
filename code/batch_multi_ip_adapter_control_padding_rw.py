import os
import re
import random
import argparse

from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from diffusers.image_processor import IPAdapterMaskProcessor
from transformers import CLIPVisionModelWithProjection
from PIL import Image, ImageOps
import cv2
import numpy as np
import torch


def sanitize_name(name: str) -> str:

    name = name.replace(" ", "_")
    return re.sub(r"[^0-9A-Za-z_.()_-]+", "_", name)

def sanitize_filename(name: str) -> str:

    
    name = name.replace("/", "_").replace("\\", "_")
    try:
        name = name.replace(os.sep, "_")
        if os.altsep:
            name = name.replace(os.altsep, "_")
    except Exception:
        pass
    name = name.replace(" ", "_")
    return re.sub(r"[^0-9A-Za-z_.()_-]+", "_", name)


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp_id",
        type=int,
        default=3,
        choices=[0, 1, 2, 3],
        help="0: no style/shape/style-prompts, 1: +Style Encoder, "
        "2: +Shape Encoder, 3: +Style Prompts (full model)",
    )
    parser.add_argument(
        "--style_dir",
        type=str,
        default="",
        help="Style images directory",
    )
    parser.add_argument(
        "--control_dir",
        type=str,
        default="",
        help="Control/shape images directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="rolled fingerprint from MorphoWave_Desktop",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Where to save generated images (all outputs go into this folder)",
    )
    parser.add_argument(
        "--filename_format",
        type=str,
        default="{dataset}__{control}__{style}.png",
        help="Output filename format. Available fields: "
        "{dataset}, {dataset_s}, {control}, {style}, {exp_id}. "
        "Example: '{dataset_s}__e{exp_id}__{control}__{style}.png'",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="UnknownDataset",
        help="",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="CUDA",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=100,
        help="",
    )
    parser.add_argument(
        "--start_idx",
        type=int,
        default=0,
        help="",
    )
    return parser.parse_args()


ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg", "bmp", "tif", "tiff")


args = parse_args()
DATASET_NAME = args.dataset_name
DATASET_NAME_SANITIZED = sanitize_name(DATASET_NAME)

if args.exp_id == 0:
    USE_STYLE_ENCODER = False
    USE_SHAPE_ENCODER = False
    USE_STYLE_PROMPTS = False
elif args.exp_id == 1:
    USE_STYLE_ENCODER = True
    USE_SHAPE_ENCODER = False
    USE_STYLE_PROMPTS = False
elif args.exp_id == 2:
    USE_STYLE_ENCODER = True
    USE_SHAPE_ENCODER = True
    USE_STYLE_PROMPTS = False
else:
    USE_STYLE_ENCODER = True
    USE_SHAPE_ENCODER = True
    USE_STYLE_PROMPTS = True

print(
    f"[Ablation] exp_id={args.exp_id} | dataset={DATASET_NAME} | "
    f"Style Encoder={USE_STYLE_ENCODER} | "
    f"Shape Encoder(ControlNet)={USE_SHAPE_ENCODER} | "
    f"Style Prompts(Style Image + Masks)={USE_STYLE_PROMPTS}"
)
def resize_and_pad_to_1024_pil(pil_img: Image.Image) -> Image.Image:

    w, h = pil_img.size
    scale = 1024.0 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)

    new_img = Image.new("RGB", (1024, 1024), color=(255, 255, 255))
    top = (1024 - new_h) // 2
    left = (1024 - new_w) // 2
    new_img.paste(resized, (left, top))
    return new_img, scale

def estimate_ridge_width(pil_img: Image.Image) -> float:


    img = np.array(pil_img.convert("L"))

    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)

    
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    orientation = 0.5 * np.arctan2(2 * grad_x * grad_y, grad_x**2 - grad_y**2)

    
    block_size = 16
    heights, widths = img.shape
    ridge_distances = []

    for i in range(0, heights - block_size, block_size):
        for j in range(0, widths - block_size, block_size):
            block = enhanced[i:i + block_size, j:j + block_size]
            angle = np.median(orientation[i:i + block_size, j:j + block_size])

            
            center_y, center_x = block_size // 2, block_size // 2
            length = 20
            line_profile = []

            for offset in range(-length, length):
                dx = int(np.cos(angle + np.pi / 2) * offset)
                dy = int(np.sin(angle + np.pi / 2) * offset)
                x = center_x + dx
                y = center_y + dy
                if 0 <= x < block_size and 0 <= y < block_size:
                    line_profile.append(block[y, x])

            if len(line_profile) > 5:
                
                signal = cv2.GaussianBlur(np.array(line_profile, dtype=np.float32), (5, 1), 0).flatten()
                peaks = find_valleys(signal)
                if len(peaks) >= 2:
                    distances = np.diff(peaks)
                    if np.all(distances > 2):
                        ridge_distances.extend(distances)

    if len(ridge_distances) == 0:
        return 0.0
    else:
        return np.mean(ridge_distances)

def find_valleys(signal, threshold_rel=0.6):
    valleys = []
    for i in range(1, len(signal) - 1):
        if signal[i] < signal[i - 1] and signal[i] < signal[i + 1]:
            if signal[i] < threshold_rel * np.max(signal):
                valleys.append(i)
    return valleys

def resize_image_by_scale(pil_img: Image.Image, scale: float) -> Image.Image:
    
    if not np.isfinite(scale) or scale <= 0:
        return pil_img

    w, h = pil_img.size
    new_w, new_h = int(w * scale), int(h * scale)
    
    if new_w <= 0 or new_h <= 0:
        return pil_img

    return pil_img.resize((new_w, new_h), Image.LANCZOS)

def pad_to_1024_centered(pil_img: Image.Image) -> Image.Image:
    
    w, h = pil_img.size

    
    if max(w, h) > 1024:
        print("too big")
        scale = 1024.0 / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        w, h = pil_img.size

    
    new_img = Image.new("RGB", (1024, 1024), color=(255, 255, 255))
    top = (1024 - h) // 2
    left = (1024 - w) // 2
    new_img.paste(pil_img, (left, top))
    return new_img

def extract_largest_contour_mask(pil_img: Image.Image) -> Image.Image:
    
    img_gray = np.array(pil_img.convert("L"))

    
    blurred = cv2.GaussianBlur(img_gray, (15, 15), 0)

    
    adaptive = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=51,
        C=10
    )

    
    kernel = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(adaptive, kernel, iterations=1)

    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Image.fromarray(dilated)

    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(img_gray)
    cv2.drawContours(mask, [largest], -1, 255, thickness=-1)

    return Image.fromarray(mask)

def apply_mask_and_blackout_background(pil_img: Image.Image, mask_img: Image.Image) -> Image.Image:
    
    
    img_np = np.array(pil_img.convert("RGB"))
    mask_np = np.array(mask_img.convert("L"))

  
    mask_3ch = np.stack([mask_np]*3, axis=-1)
    masked_img = np.where(mask_3ch == 255, img_np, 0)

    
    return Image.fromarray(masked_img)


def pil_to_cv2(image_pil):
    image_np = np.array(image_pil)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Please run on a CUDA-enabled machine or modify the script to support CPU.")

torch.cuda.set_device(args.gpu)
device = f"cuda:{args.gpu}"
base_model = "stabilityai/stable-diffusion-xl-base-1.0"
controlnet_model = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float16
).to(device)
image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=torch.float16
).to(device)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    base_model,
    controlnet=controlnet_model,
    torch_dtype=torch.float16,
    image_encoder=image_encoder,
    variant="fp16",
    add_watermarker=False,
).to(device)

if USE_STYLE_ENCODER:
    if USE_STYLE_PROMPTS:
        
        pipe.load_ip_adapter(
            [
                "ostris/ip-composition-adapter",
                "",
            ],
            subfolder=["", ""],
            weight_name=[
                "ip_plus_composition_sdxl.safetensors",
                "ip_adapter.bin",
            ],
            image_encoder_folder=None,
        )
        scale_1 = {
            "down": [[1.0, 1.0]],
            "mid": [[2.0, 1.0]],
            "up": {"block_0": [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], "block_1": [[0.0, 1.0]]},
        }
        pipe.set_ip_adapter_scale([1.8, scale_1])
    else:
       
        pipe.load_ip_adapter(
            "ostris/ip-composition-adapter",
            subfolder="",
            weight_name="ip_plus_composition_sdxl.safetensors",
            image_encoder_folder=None,
        )
        pipe.set_ip_adapter_scale(1.8)

processor = IPAdapterMaskProcessor()


style_dir = args.style_dir
control_dir = args.control_dir
if not os.path.isdir(style_dir):
    raise FileNotFoundError(f"--style_dir not found or not a directory: {style_dir}")
if not os.path.isdir(control_dir):
    raise FileNotFoundError(f"--control_dir not found or not a directory: {control_dir}")

output_root = args.output_dir
os.makedirs(output_root, exist_ok=True)

control_files = sorted([f for f in os.listdir(control_dir) if f.lower().endswith(ALLOWED_EXTENSIONS)])
if len(control_files) == 0:
    raise FileNotFoundError(f"No control images found in: {control_dir}")

style_files = [f for f in os.listdir(style_dir) if f.lower().endswith(ALLOWED_EXTENSIONS)]
if len(style_files) == 0:
    raise FileNotFoundError(f"No style images found in: {style_dir}")

random.shuffle(control_files)

num_to_generate = args.num_images
if num_to_generate <= 0:
    raise ValueError(f"--num_images must be > 0 (got {num_to_generate})")

start_idx = args.start_idx
if start_idx < 0:
    raise ValueError(f"--start_idx must be >= 0 (got {start_idx})")

for i in range(num_to_generate):
    idx = start_idx + i
    ctrl_name = control_files[i % len(control_files)]
    ctrl_path = os.path.join(control_dir, ctrl_name)
    style_name = random.choice(style_files)
    style_path = os.path.join(style_dir, style_name)
    
    style_image = Image.open(style_path)
    style_img_padded, style_scale = resize_and_pad_to_1024_pil(style_image)
    style_mask = extract_largest_contour_mask(style_img_padded)
    background_mask = ImageOps.invert(style_mask)

    
    mask1 = processor.preprocess([style_mask], height=1024, width=1024)
    mask2 = processor.preprocess([style_mask, background_mask], height=1024, width=1024)
    mask2 = mask2.reshape(1, 2, mask2.shape[2], mask2.shape[3])

    control_image = Image.open(ctrl_path)

    style_ridge_width = estimate_ridge_width(style_img_padded)
    control_ridge_width = estimate_ridge_width(control_image)
    
    if control_ridge_width <= 0 or style_ridge_width <= 0:
        resize_ratio = 1.0
    else:
        resize_ratio = style_ridge_width / control_ridge_width
    control_resized = resize_image_by_scale(control_image, resize_ratio)
    control_final = pad_to_1024_centered(control_resized)

    input_image = pil_to_cv2(control_final)
    detected_map = cv2.Canny(input_image, 50, 200)
    canny_map = Image.fromarray(cv2.cvtColor(detected_map, cv2.COLOR_BGR2RGB))
    canny_map = apply_mask_and_blackout_background(canny_map, style_mask)
    
    composition_image = style_img_padded
    bands = composition_image.getbands()
    white_color = tuple(255 for _ in bands)
    background = Image.new(
        composition_image.mode,
        composition_image.size,
        white_color,
    )

   
    pipe_kwargs = dict(
        prompt=args.prompt,
        negative_prompt="",
        image=canny_map,
        guidance_scale=6.0,
        num_inference_steps=25,
        controlnet_conditioning_scale=0.5 if USE_SHAPE_ENCODER else 0.0,
    )

    if USE_STYLE_ENCODER:
       
        if USE_STYLE_PROMPTS:
            
            pipe_kwargs["ip_adapter_image"] = [composition_image, [style_img_padded, background]]
            pipe_kwargs["cross_attention_kwargs"] = {"ip_adapter_masks": [mask1, mask2]}
        else:
          
            pipe_kwargs["ip_adapter_image"] = [style_img_padded]

   
    gen = pipe(**pipe_kwargs).images[0]
    
    gen = ImageOps.grayscale(gen)
    ctrl_stem = os.path.splitext(ctrl_name)[0]
    style_stem = os.path.splitext(style_name)[0]
    
    out_filename = args.filename_format.format(
        dataset=DATASET_NAME,
        dataset_s=DATASET_NAME_SANITIZED,
        control=ctrl_stem,
        style=style_stem,
        exp_id=args.exp_id,
        idx=idx,
    )
    out_filename = sanitize_filename(out_filename)
    out_path = os.path.join(output_root, out_filename)
   
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gen.save(out_path)

    if (i + 1) % 10 == 0 or (i + 1) == num_to_generate:
        print(f"Progress: {i + 1}/{num_to_generate} | last control={ctrl_name} | last style={style_name}")
