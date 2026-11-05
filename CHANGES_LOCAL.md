# UniMERNet 本地修改清单

> 整理日期：2026-11-03
> 当前分支：`fix/demo-headless-display`
> 环境：昇腾 910B3 (8 卡 NPU)，conda env `uniMERNet_py2.9`，torch 2.9.0 + torch-npu 2.9.0，aarch64 / openEuler(HCE 2.0)

---

## 一、已提交上游（PR #98）

**分支**：`fix/demo-headless-display`，commit `7966949`
**PR**：https://github.com/opendatalab/UniMERNet/pull/98（状态 open，Mergeable=True）

### demo.py — 无显示器服务器避免 cv2.imshow 崩溃
- `process_single_image` 末尾：把无条件 `cv2.imshow/waitKey/destroyAllWindows` 改为检测 `$DISPLAY`，有显示器才弹窗，无则 `cv2.imwrite` 存盘到 `<原名>_out.png` 并打印路径。
- **注意**：此修复在工作区已被本地回退（见二.1），但 PR #98 的 commit 仍保留正确版本。

---

## 二、本地未提交改动（工作区，tracked）

### 1. demo.py
**(a) NPU 自动迁移守卫**（文件顶部，`import torch` 之后）
```python
try:
    import torch_npu  # noqa: F401
    if torch.npu.is_available():
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
except ImportError:
    pass
```
- 作用：装了 torch_npu 且有 NPU 时，自动把 `torch.cuda.*` 重定向到 `torch.npu.*`，源码 device 行不用改。
- ⚠️ **已知副作用**：在这台 8 卡机器上，守卫会让 `torch.cuda.is_available()` 返回 True，于是 `device = "cuda" if cuda.is_available() else "cpu"` 实际落到 NPU——即"想跑 CPU"时会被偷偷改成 NPU。如需纯 CPU，临时注释整个 try 块。

**(b) process_single_image 增加 Markdown 输出**
- 新增参数 `md_path`，新增方法 `save_to_markdown(image_path, latex_code, md_path)`：把识别结果追加写入 markdown 表格（`| 图片名称 | LaTeX 源码 | 公式预览 |`，预览列用 `$$...$$` 包裹）。
- `__main__` 增加 `md_output = .../recognition_results.md`，调用改为 `process_single_image(image_path, md_output)`。

**(c) headless 修复被本地回退**
- `process_single_image` 末尾的 `DISPLAY` 检测分支被注释掉，恢复成无条件 `cv2.imshow('Original Image', open_cv_image); cv2.waitKey(0); cv2.destroyAllWindows()`。
- ⚠️ 后果：在无显示器服务器上 `python demo.py` 会再次 `qt.qpa.xcb: could not connect to display` 崩溃。如需在服务器跑，恢复 PR #98 的 DISPLAY 检测版本。

### 2. test.py
**(a) NPU 自动迁移守卫**（同 demo.py，文件顶部）

**(b) bleu 指标改用本地路径**
```python
# 原：bleu = evaluate.load("bleu", keep_in_memory=True, experiment_id=...)
bleu = evaluate.load("/workspace/UniMERNet/local_metrics/bleu/bleu.py", keep_in_memory=True, experiment_id=...)
```
- 原因：服务器离线，`evaluate.load("bleu")` 要联网下载，改用本地 `local_metrics/bleu/bleu.py`。

### 3. unimernet_app.py（streamlit GUI）
**(a) NPU 自动迁移守卫**（文件顶部，同上）

**(b) `display_image_cropped`（mode2 用）**
- `st.image(cropped_image, use_column_width=True)` → `st.image(cropped_image, width="stretch")`
- 原因：streamlit 1.66 已废弃 `use_column_width`，`width="stretch"` 是其等价替代。

**(c) `run_mode1` 最小改动修复（保留上游嵌套结构，根治公式偶发空白）**

> ⚠️ **诊断更正**：此前文档/记忆把根因记成"嵌套 column 不可靠"——**这是误诊**。真正根因只有一个：streamlit 在一次脚本运行的**首次渲染**时，会把排在"耗时 cache miss（首次推理 `infer_image`）"**之后**的元素丢掉，刷新 / `st.rerun()` 后恢复。`width` 参数重命名、嵌套 column 都是无辜的。

- **根因（唯一）**：`@st.cache_data` 装饰的 `infer_image` 首次对某张图推理耗时数秒，紧随其后的 `st.latex` 在本次脚本运行的首次渲染中被丢弃，需手动刷新才出现。上游原始顺序里 `st.image` 在推理前（图片安全）、`st.latex` 在推理后（公式偶发丢）。
- **回归是怎么来的（已避开）**：一度误诊为"嵌套 column bug"，把 `inferences` 计算挪到列块外/前，推理跑到 `st.image` 前面，把原本安全的图片也变成"排在耗时操作后"，引入图片回归。现已放弃该改法。
- **最终修复（最小改动，保留上游嵌套 `with col2:` in `with col1:`）**——`run_mode1` 相对上游只改两处：
  1. `st.image(pil_image, use_column_width=True)` → `st.image(pil_image, use_container_width=True)`（去 streamlit 1.66 废弃告警）；
  2. `with col2:` 内、`inferences` 计算之后、`for` 循环之前，插入按图片 hash 的 `st.rerun()`：
     ```python
     with col2:
         inferences = [infer_image(processor, pil_image, bbox) for bbox in bbox_list]
         _img_hash = get_canvas_hash(pil_image)
         if st.session_state.get("_rendered_latex") != _img_hash:
             st.session_state._rendered_latex = _img_hash
             st.rerun()
         for idx, (bbox, inference) in enumerate(...):
             st.latex(inference)
     ```
  - 机理：首次运行——`st.image` 先渲染（在推理前，图片必显示）→ 推理（cache miss）→ hash 不符 → `st.rerun()`；rerun 时——推理已缓存（快）→ hash 符合跳过 rerun → `st.latex` 稳定渲染。图片、公式首次都显示，无需手动刷新。
- **排查过程**（排除项）：验证过 `width="stretch"` 合法、`repr(inference)` 干净无隐藏字符、干净字面量能渲染、程序生成黑方块能渲染——确认非参数/内容问题，是首次渲染丢元素。
- 验证：多次上传/切模式/重跑均稳定显示输入图与公式。

**(d) `run_mode1` 输入图 `st.image` 参数**
- `use_column_width=True`（streamlit 1.66 废弃）→ `use_container_width=True`。仅改参数名，入参仍用上游原始的 `pil_image`（未改 `np.array`，保持最小改动）。

---

## 三、配置文件改动（未纳入 git 跟踪）

### environment.yml
- `ml-dtypes==0.6.0` → 先降为 `0.5.1`，后整行删除。
- 原因：`ml-dtypes 0.6.0` 依赖 `numpy>=2.0.0`，与锁定的 `numpy==1.26.4` 冲突；该项目不实际依赖 ml-dtypes。
- ⚠️ 该文件不在 git 跟踪中（`git diff` 报 unknown path），需确认其位置。

---

## 四、包内部文件

### unimernet/__init__.py
- **未修改**（曾尝试加入 NPU 守卫，按用户要求已还原成上游原样）。
- NPU 迁移逻辑只放在顶层入口脚本（demo.py / test.py / unimernet_app.py），不污染包内部。

---

## 五、新增的本地脚本（untracked，非修改既有文件）

以下为新增文件，非对既有源码的修改：
- `check_ssim.py`、`convert_to_cdm_input.py`、`download_dataset.py`、`download_test_zip.py`、`hfd.sh` — 数据/工具脚本
- `local_metrics/bleu/` — 本地 bleu 指标（test.py 引用）
- `UniMER_Dataset/`、`train/` — 数据/训练相关
- `recognition_results.md`、`my_tran_result.json`、`asset/01_result.md` — 运行产出
- `asset/test_imgs/0000001_out.png` — demo.py headless 存盘产出

---

## 六、待办 / 待决定

1. **NPU 守卫劫持 CPU 设备**：当前守卫在 8 卡机器上会把 CPU 路径偷偷改成 NPU。建议改成"只在显式要求 NPU 时激活"（如环境变量 `USE_NPU=1` 或显式 device 参数）。
2. **demo.py headless 修复回退**：工作区把 DISPLAY 检测注释掉了，服务器上跑会崩。决定是否恢复。
3. **mode2 (`run_mode2`) 列结构**：若 Manual Selection 也偶发丢元素，照 mode1 思路把列块理成同级。
4. **train.py**：尚未加 NPU 守卫，若要在 NPU 上训练需补上。
5. **st.image width 参数**：mode1 输入图最终用 `use_container_width=True` + `np.array(pil_image)`，已稳定显示，无需再调。
6. **run_mode1 渲染顺序**：已定稿（图片在推理前 + 推理后按 hash rerun 保公式）。若后续 streamlit 升级后 `st.rerun()` 行为变化导致循环，检查 `_rendered_latex` hash 逻辑。
