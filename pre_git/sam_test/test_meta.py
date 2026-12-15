import os
import torch
import numpy as np
# import supervision as sv
import matplotlib.pyplot as plt
from PIL import Image

import sam3
print("SAM 3 location:", sam3.__path__)

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
print("SAM 3 imports successful!")

DEVICE = 'cuda'
sam = build_sam3_image_model(bpe_path="/auto/plzen1/home/hamarm/mpv/installations/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
processor = Sam3Processor(sam, device=DEVICE, confidence_threshold=0.5)
print('SAM 3 ready')

inputPath = r"/auto/plzen1/home/hamarm/mpv/images/SalamanderID2025/test/1b52df2eeef52c8f_226.jpg"
outputPath = r"/auto/plzen1/home/hamarm/mpv/installations/test_img.png"

TEXT_PROMPT = 'animal'

image_pil = Image.open(inputPath).convert('RGB')
img = np.array(image_pil)

with torch.inference_mode():
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):
        state = processor.set_image(image_pil)
        output = processor.set_text_prompt(
            state=state,
            prompt=TEXT_PROMPT
        )

masks_t = output["masks"]
masks = masks_t.detach().cpu().numpy().astype(bool)
print('inference successful')

# Some SAM 3 outputs use (N,1,H,W); normalize to (N,H,W).
if masks.ndim == 4 and masks.shape[1] == 1:
    masks = masks[:, 0]
if len(masks) == 0:
    masks = np.empty((0, img.shape[0], img.shape[1]), dtype=bool)
    
segmented = np.multiply(masks[0,:,:].reshape(masks.shape[1], masks.shape[2], 1), img)

plt.imsave(outputPath, segmented)
    
