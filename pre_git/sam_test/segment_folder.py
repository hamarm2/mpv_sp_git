import os
import torch
import numpy as np
# import supervision as sv
import matplotlib.pyplot as plt
from PIL import Image

#for subdirPath, unused, filenames in os.walk(os.path.join("data", "images", "SalamanderID2025", "test")):
#    for filename in filenames:
#        if not filename.endswith(".json"): continue
#        jointPaths[str.split(filename,'_')[0]] = os.path.join(subdirPath, filename)

import sam3
print("SAM 3 location:", sam3.__path__)

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
print("SAM 3 imports successful!")

DEVICE = 'cuda'
sam = build_sam3_image_model()
processor = Sam3Processor(sam, device=DEVICE, confidence_threshold=0.5)
print('SAM 3 ready')

inputPath = r"D:\5ZS\MPV\sam_test\input"
outputPath = r"D:\5ZS\MPV\sam_test\output"

filenames = os.listdir(inputPath)
TEXT_PROMPT = 'animal'
for filename in filenames:
    fullPath = os.path.join(inputPath, filename)
    print(fullPath)
    
    image_pil = Image.open(fullPath).convert('RGB')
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
    
    # Some SAM 3 outputs use (N,1,H,W); normalize to (N,H,W).
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if len(masks) == 0:
        masks = np.empty((0, img.shape[0], img.shape[1]), dtype=bool)
        
    segmented = np.multiply(masks[0,:,:].reshape(masks.shape[1], masks.shape[2], 1), img)
    
    plt.imsave(os.path.join(outputPath, filename), segmented)
    
