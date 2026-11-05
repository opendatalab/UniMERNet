import os
from huggingface_hub import hf_hub_download

# 使用 Hugging Face 镜像源（国内访问极快且稳定）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

print("开始下载 UniMER-Test.zip 测试集...")
try:
    downloaded_file = hf_hub_download(
        repo_id="OpenDataLab/UniMER-Dataset",
        filename="raw/UniMER-Test.zip",
        repo_type="dataset",
        local_dir="/workspace/UniMERNet/OpenDataLab___UniMER-Dataset"
    )
    print(f"下载成功！文件保存在: {downloaded_file}")
except Exception as e:
    print(f"下载遇到错误: {e}")
    print("建议：如果镜像源偶尔超时，请直接在浏览器访问 https://huggingface.co/datasets/OpenDataLab/UniMER-Dataset 手动下载该文件并上传到服务器对应目录。")
