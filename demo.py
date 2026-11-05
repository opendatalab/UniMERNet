import argparse
import os
import sys
import numpy as np

import cv2
import torch
try:
    import torch_npu  # noqa: F401
    if torch.npu.is_available():
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
except ImportError:
    pass
from PIL import Image

sys.path.insert(0, os.path.join(os.getcwd(), ".."))
from unimernet.common.config import Config
import unimernet.tasks as tasks
from unimernet.processors import load_processor

class ImageProcessor:
    def __init__(self, cfg_path):
        self.cfg_path = cfg_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.vis_processor = self.load_model_and_processor()

    def load_model_and_processor(self):
        args = argparse.Namespace(cfg_path=self.cfg_path, options=None)
        cfg = Config(args)
        task = tasks.setup_task(cfg)
        model = task.build_model(cfg).to(self.device)
        vis_processor = load_processor('formula_image_eval', cfg.config.datasets.formula_rec_eval.vis_processor.eval)

        return model, vis_processor

    def process_single_image(self, image_path, md_path):
        try:
            raw_image = Image.open(image_path)
        except IOError:
            print(f"Error: Unable to open image at {image_path}")
            return
        # Convert PIL Image to OpenCV format
        open_cv_image = np.array(raw_image)
        # Convert RGB to BGR
        if len(open_cv_image.shape) == 3:
            # Convert RGB to BGR
            open_cv_image = open_cv_image[:, :, ::-1].copy()
        # Display the image using cv2

        image = self.vis_processor(raw_image).unsqueeze(0).to(self.device)
        output = self.model.generate({"image": image})
        pred = output["pred_str"][0]
        
        self.save_to_markdown(image_path,pred,md_path)
        
        print(f'Prediction:\n{pred}')

        # if os.environ.get('DISPLAY'):
        cv2.imshow('Original Image', open_cv_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        # else:
        #     out_path = os.path.join(os.path.dirname(image_path), os.path.splitext(os.path.basename(image_path))[0] + '_out.png')
        #     cv2.imwrite(out_path, open_cv_image)
        #     print(f'No display detected; saved original image to: {out_path}')

        return pred
    def save_to_markdown(self, image_path, latex_code, md_path):
        file_exists = os.path.isfile(md_path)
        img_name = os.path.basename(image_path)
        
        with open(md_path, 'a', encoding='utf-8') as f:
            # 如果是新文件，先写表头
            if not file_exists:
                f.write("# UniMERNet 识别结果汇总\n\n")
                f.write("| 图片名称 | LaTeX 源码 | 公式预览 |\n")
                f.write("| :--- | :--- | :--- |\n")
            
            # 写入识别结果
            # 使用 $$ 包裹公式以便 Markdown 预览器渲染
            f.write(f"| {img_name} | `{latex_code}` | $${latex_code}$$ |\n")

if __name__ == "__main__":

    root_path = os.path.abspath(os.getcwd())
    config_path = os.path.join(root_path, "configs/demo.yaml")

    # 设定输出的 Markdown 文件路径
    md_output = os.path.join(root_path, "recognition_results.md")

    processor = ImageProcessor(config_path)

    # Process a single image located at the specified path
    image_path = os.path.join(root_path, 'asset/test_imgs', '0000001.png')
    
    latex_code = processor.process_single_image(image_path,md_output)
    
    print("\n--- 识别结束 ---")
    print(f"结果已追加至: {md_output}")

