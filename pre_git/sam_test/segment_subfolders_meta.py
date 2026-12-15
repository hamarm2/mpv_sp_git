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
#sam = build_sam3_image_model()
processor = Sam3Processor(sam, device=DEVICE, confidence_threshold=0.5)
print('SAM 3 ready')

#inputPath = r"D:\5ZS\MPV\sam_test\input_multi"
#outputPath = r"D:\5ZS\MPV\sam_test\output_multi"
inputPath = r"/auto/plzen1/home/hamarm/mpv/images/SeaTurtleID2022/train"
outputPath = r"/auto/plzen1/home/hamarm/mpv/images_segm_general/SeaTurtleID2022/train"

filenames = os.listdir(inputPath)
#TEXT_PROMPT = 'sea turtle'
TEXT_PROMPT = 'animal'

def infer(processor):
    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            output = processor.set_text_prompt(
                state=state,
                prompt=TEXT_PROMPT
            )
    return output

for subdirPath, unused, filenames in os.walk(inputPath):
    
    subdirName = os.path.basename(subdirPath)
    outputSubDir = os.path.join(outputPath, subdirName)
    os.mkdir(outputSubDir)
    for filename in filenames:
        
        fullPath = os.path.join(subdirPath, filename)
        print(filename)
        
        image_pil = Image.open(fullPath).convert('RGB')
        img = np.array(image_pil)
        
        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):
                state = processor.set_image(image_pil)

        objectiveAchieved = False
        thr = 0.5
        processor.set_confidence_threshold(thr)
        masks = None
        while not objectiveAchieved:
            output = infer(processor)

            masks_t = output["masks"]
            masks = masks_t.detach().cpu().numpy().astype(bool)

            # Some SAM 3 outputs use (N,1,H,W); normalize to (N,H,W).
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            if len(masks) == 0:
                print("no mask detected with treshold " + str(thr))
                masks = np.empty((1, img.shape[0], img.shape[1]), dtype=bool)
                thr = thr - 0.05
                if thr <= 0: break 
                processor.set_confidence_threshold(thr)
            else: 
                objectiveAchieved = True
            
        print(masks.shape)
        masks = np.any(masks, axis=0)
        segmented = np.multiply(masks.reshape(masks.shape[0], masks.shape[1], 1), img)
        
        plt.imsave(os.path.join(outputSubDir, filename), segmented)
    
print(torch.cuda.get_device_name(0))