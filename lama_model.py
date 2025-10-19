import torch
import torch.nn as nn
import numpy as np
import os
import cv2
from PIL import Image

os.environ["LAMA_MODEL_URL"] = "models/big-lama.pt"
LAMA_MODEL_URL = os.environ.get(
    "LAMA_MODEL_URL",
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
)
LAMA_MODEL_MD5 = os.environ.get("LAMA_MODEL_MD5", "e3aa4aaa15225a33ec84f9f4bc47e500")

def norm_img(np_img):
    if len(np_img.shape) == 2:
        np_img = np_img[:, :, np.newaxis]
    np_img = np.transpose(np_img, (2, 0, 1))
    np_img = np_img.astype("float32") / 255
    return np_img

def load_jit_model(url_or_path, device, model_md5: str):
    model_path = url_or_path
    model = torch.jit.load(model_path, map_location="cpu").to(device)
    model.eval()
    return model
   
class LaMa:
    name = "lama"
    pad_mod = 8

    def __init__(self, device='cpu'):
        self.device = device
        self.init_model(device)

    def init_model(self, device, **kwargs):
        self.model = load_jit_model(LAMA_MODEL_URL, device, LAMA_MODEL_MD5).eval()

    def forward(self, image, mask):
        """Input image and output image have same size
        image: [H, W, C] RGB
        mask: [H, W]
        return: BGR IMAGE
        """
        # 如果输入是BGR格式（OpenCV），需要转换为RGB
        if isinstance(image, np.ndarray) and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
            
        image_norm = norm_img(image_rgb)
        mask_norm = norm_img(mask)

        mask_binary = (mask_norm > 0) * 1
        image_tensor = torch.from_numpy(image_norm).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(mask_binary).unsqueeze(0).to(self.device)

        inpainted_image = self.model(image_tensor, mask_tensor)

        cur_res = inpainted_image[0].permute(1, 2, 0).detach().cpu().numpy()
        cur_res = np.clip(cur_res * 255, 0, 255).astype("uint8")
        # 转换回BGR格式以适配OpenCV
        cur_res = cv2.cvtColor(cur_res, cv2.COLOR_RGB2BGR)
        return cur_res