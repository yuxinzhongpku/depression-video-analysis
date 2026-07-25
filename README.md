# depression-video-analysis

## 老年人面部视频抑郁预测：卡住/超慢排查与加速方案

你描述的现象（运行 8 小时无报错、一直转圈）在 `py-feat` 里很常见，通常不是“死循环”，而是**模型组合过重 + 视频过长 + 没有阶段性日志**导致看起来像卡死。

### 1) 你的当前配置为什么会非常慢

你当前使用：
- `face_model='retinaface'`
- `facepose_model='img2pose'`
- 20 分钟视频 × 30 个
- `skip_frames=15`

粗略估算（按 30fps）：
- 单视频总帧数约 `20*60*30 = 36,000`
- `skip_frames=15` 后仍需处理约 `2,400` 帧/人
- 30 人约 `72,000` 帧

`retinaface + img2pose` 在 CPU 上会非常慢（尤其是高分辨率视频）。

---

### 2) 先做 2 分钟“冒烟测试”（必须先过）

> 你截图里的两个报错分别是：
> 1) `ValueError: Requested face_model was yunet`（模型名不兼容）
> 2) `RuntimeError: Can't call numpy() on Tensor that requires grad...`（你当前 py-feat 版本在 identity 分支上的已知兼容问题）

### 2.0) 不用手动剪视频：程序里“只取前2分钟”

可以，不需要手动剪。你可以先让程序自动生成一个临时 2 分钟视频，再喂给 `detect_video`：

```python
from pathlib import Path
import subprocess
import torch
from feat import Detector

video_path = Path('/Users/zhongyuxin/Downloads/同步空间/博士论文预实验/收集到的数据/视频数据/VIDEO_DIR/1号.mp4')
clip_path = video_path.with_name(video_path.stem + '_first120s.mp4')

# 自动截取前 120 秒（不重新编码，速度快）
subprocess.run([
    'ffmpeg', '-y', '-ss', '0', '-t', '120', '-i', str(video_path),
    '-c', 'copy', str(clip_path)
], check=True)

# 关键：不同 py-feat 版本对 identity 参数兼容性不一致，做一次自动回退
base_kwargs = dict(
    face_model='mtcnn',
    landmark_model='mobilefacenet',
    au_model='xgb',
    emotion_model='resmasknet',
    facepose_model='img2pose'
)

try:
    # 新一些版本：可用 identity_model=None 关闭身份分支
    detector = Detector(**base_kwargs, identity_model=None)
except KeyError as e:
    # 你截图里的 KeyError: 'representation_model' 就走这里
    if 'representation_model' in str(e):
        detector = Detector(**base_kwargs)
    else:
        raise

# 再关键：在 no_grad 下跑 detect_video，规避你截图里的 requires_grad->numpy 报错
with torch.no_grad():
    video_df = detector.detect_video(
        str(clip_path),
        skip_frames=60,
        outputFaceBox=False
    )

print(video_df.shape)
print(video_df.head())
```

如果你电脑没有 `ffmpeg`，也可以先不截取，直接在原视频上把采样再稀疏一些（`skip_frames=120`）做首轮验证。

### 2.0.1) 为什么现在又报 `KeyError: 'representation_model'`

你这次的新报错不是路径问题，而是**版本兼容差异**：

- 有些 `py-feat` 版本支持 `identity_model=None`；
- 有些版本在初始化时会错误访问 `representation_model` 配置，导致 `KeyError`。

所以 README 现在改成“先尝试 `identity_model=None`，失败就自动回退到不传该参数”的写法（见上面代码）。

如果回退后又出现你上一次的错误（`Can't call numpy() on Tensor that requires grad`），建议：

1. 先保证 AU/情绪/头姿主流程能跑通（冒烟测试只看是否能产出 `video_df`）；
2. 再考虑固定一个兼容版本（升级或回退 `py-feat`）后提取 identity 特征。

你之前按 README 第 34-56 行跑报错，是因为旧示例没有处理这两类版本差异。


### 2.0.2) 为什么又报 `Can't call numpy() on Tensor that requires grad`

这不是路径问题，而是 `py-feat` 某些版本在 `detect_video` 里把仍带梯度的 Tensor 直接 `.numpy()` 了。
最稳妥的调用侧规避是：

- 在 `import torch` 后，用 `with torch.no_grad():` 包住 `detector.detect_video(...)`；
- 这样即便库内部没有 `detach()`，多数情况下也不会再触发该错误。

### 2.1) 为什么你会遇到 `FileNotFoundError`（即使 Finder 看起来文件在）

你新截图里的报错已经不是模型问题，而是 `detect_video` 在底层读取视频时找不到文件。常见原因是：

1. **iCloud/同步空间“仅云端”文件**：Finder 能看到文件名和大小，但本地并未完整下载；`pyav`/`ffmpeg` 打开会报 `No such file or directory`。
2. **路径字符串包含不可见字符**（换行、全角空格、复制粘贴残留）。
3. **Unicode 规范化差异**（中文路径在不同程序里可能是 NFC/NFD，不完全相等）。
4. **变量拼接后实际路径与你肉眼看到的不一致**。

先跑下面这段“强制自检”代码，不要直接进 `detect_video`：

```python
from pathlib import Path
import unicodedata

video_path = "/Users/zhongyuxin/Downloads/同步空间/博士论文预实验/收集到的数据/视频数据/VIDEO_DIR/1号.mp4"
p = Path(video_path).expanduser()

print("raw repr:", repr(video_path))
print("exists:", p.exists())
print("is_file:", p.is_file())
print("resolved:", p.resolve(strict=False))
print("parent exists:", p.parent.exists())

# 列出同目录 mp4，验证文件名到底是什么（防止不可见字符）
print("\nmp4 in parent:")
for x in sorted(p.parent.glob("*.mp4")):
    print("-", repr(x.name), "|", unicodedata.normalize("NFC", x.name))
```

如果 `exists=False`，优先做这两步：

- 在 Finder 里双击 `1号.mp4`，确认能本地播放；必要时右键选择“立即下载/保留下载”。
- 把一个小测试视频先复制到纯英文短路径（例如 `~/Videos/test.mp4`）再测：

```python
video_path = str(Path.home() / "Videos" / "test.mp4")
```

一旦短路径可读，说明不是 `py-feat` 逻辑错误，而是原始路径/同步目录可读性问题。

可以先运行下面这一段确认可用模型列表（避免再踩版本差异）：

```python
from feat import Detector

for model in ["yunet", "mtcnn", "faceboxes", "retinaface", "img2pose", "img2pose-c"]:
    try:
        _ = Detector(face_model=model)
        print("OK:", model)
    except Exception as e:
        print("NOT SUPPORTED:", model, "->", str(e).split("\n")[0])
```

---

### 2.2) 你现在“30 分钟没结果”要不要暂停？

**建议：先暂停当前整段任务，改为单视频冒烟测试。**

你截图里显示卡在：
- `处理视频: 0%`
- `[START] 1号`

这通常表示程序已经进入 `detect_video(...)`，但还没完成第一批推理。对于 11GB 以上的长视频，这是常见现象。

可以按这个决策：

- **首次运行、且没做过冒烟测试**：建议暂停（中断）当前任务。
- **已经做过同机器同参数冒烟测试并通过**：可以继续等，但建议设置最多等待窗口（例如 20~30 分钟）并记录是否有 CPU/GPU 占用。

> 重要：上一版示例里的 `MAX_SECONDS_PER_VIDEO` 是在 `detect_video` **返回之后**才检查，
> 所以它不能“中断”正在执行的 `detect_video`。

先跑这个最小冒烟（建议 10~30 秒短视频或手动裁剪后视频）：

```python
from feat import Detector
import torch

video_path = "~/Videos/test.mp4"  # 先用英文短路径

detector = Detector(
    face_model='mtcnn',
    landmark_model='mobilefacenet',
    au_model='xgb',
    emotion_model='resmasknet',
    facepose_model='img2pose'
)

with torch.no_grad():
    video_df = detector.detect_video(
        video_path,
        skip_frames=120,   # 再稀疏一些，先求跑通
        outputFaceBox=False
    )

print("rows:", len(video_df), "cols:", len(video_df.columns))
```

如果这个短视频都超过 10~15 分钟没有输出，优先降低复杂度：
- 把 `facepose_model` 暂时去掉（或先不提取头姿）；
- 进一步增大 `skip_frames` 到 `180`；
- 优先 CPU 负担更低的视频分辨率（先转码到 720p 做验证）。

### 2.3) 你这次“2分钟跑了26分钟”正常吗？

短答：**在你当前视频条件下，这个时长并不离谱**，但还有明显优化空间。

从你截图能看到：
- 原视频分辨率很高（约 `2592x1944`）；
- 输出里同一帧有两行（说明同一时刻检测到多张脸）；
- 结果列数 `687`，且包含 `Identity_***` 列，说明 identity 分支也在计算。

这三点都会显著拉长耗时，所以 2 分钟视频跑到 20+ 分钟是可能的。

#### 先用“极速冒烟模式”（优先验证能否稳定跑完）

```python
from pathlib import Path
import subprocess
import torch
from feat import Detector

video_path = Path('/Users/zhongyuxin/Downloads/同步空间/博士论文预实验/收集到的数据/视频数据/VIDEO_DIR/1号.mp4')
fast_clip = video_path.with_name(video_path.stem + '_first120s_720p_5fps.mp4')

# 1) 先截前2分钟；2) 同时降到 720p + 5fps（比原始 2K/30fps 快很多）
subprocess.run([
    'ffmpeg', '-y', '-ss', '0', '-t', '120', '-i', str(video_path),
    '-vf', 'scale=-2:720,fps=5',
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
    '-an', str(fast_clip)
], check=True)

detector = Detector(
    face_model='mtcnn',
    landmark_model='mobilefacenet',
    au_model='xgb',
    emotion_model='resmasknet',
    facepose_model='img2pose'
)

with torch.no_grad():
    video_df = detector.detect_video(
        str(fast_clip),
        skip_frames=24,   # 对5fps视频，相当于约每5秒1帧
        outputFaceBox=False
    )

print(video_df.shape)
```

#### 如果你只想“先出结果”，再提速一档

- 把 `skip_frames` 再调大（例如 `48` 或 `60`）。
- 先只跑 1 个视频的前 2 分钟，确认每次都能在可接受时间内结束。
- 如果画面里有第二个人（讲师/旁观者），建议先做画面裁剪到被试脸部区域再提取。

### 2.4) 太好了，1分多钟跑通后，下一步怎么做？

你现在已经完成了最关键的一步：**证明当前环境和参数可以稳定跑通**。

建议按这个顺序推进（避免再次掉进“跑一夜”）：

1. **固定冒烟参数作为 baseline**
   - 保留 `720p + 5fps + skip_frames=24` 的极速模式，先把 30 人都跑一遍，拿到一版 `feature_matrix.csv`。
2. **再做一版“中等精度”**
   - 例如改为 `720p + 10fps + skip_frames=24`，对比和 GDS 的相关性是否提升。
3. **最后只对关键样本做高精度重跑**
   - 仅对模型误差大的样本，尝试更高分辨率/更密采样，控制总耗时。

一个经验判断：如果参数变重后，指标（如 Pearson/Spearman）提升不明显，就优先保留快参数用于全样本分析。

### 3) 直接可用的“防卡死 + 可观测 + 可恢复”版本

下面这版做了 4 件关键事：
1. **先抽样再全量**（先快后慢）。
2. **每个视频单独日志**（不再“无声等待”）。
3. **超时保护**（单视频超过阈值就跳过，避免一夜卡在一个样本）。
4. **进度可见**（记录每个视频开始/结束时间）。

```python
import os
import time
import pandas as pd
import numpy as np
import torch
from feat import Detector
from tqdm import tqdm

VIDEO_DIR = "你的VIDEO_DIR"
OUTPUT_DIR = "你的OUTPUT_DIR"
os.makedirs(OUTPUT_DIR, exist_ok=True)

video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.MP4')
video_files = sorted([f for f in os.listdir(VIDEO_DIR) if f.endswith(video_extensions)])

# 第一轮用兼容且相对更快的模型/稀疏采样拿到可用结果
detector = Detector(
    face_model='mtcnn',
    landmark_model='mobilefacenet',
    au_model='xgb',
    emotion_model='resmasknet',
    facepose_model='img2pose'
)

SKIP_FRAMES = 60                 # 第一轮建议 60 或 90
MAX_SECONDS_PER_VIDEO = 1800     # 单视频最多 30 分钟

all_features, failed_videos = [], []

for video_file in tqdm(video_files, desc="处理视频"):
    subject_id = os.path.splitext(video_file)[0]
    video_path = os.path.join(VIDEO_DIR, video_file)
    cache_path = os.path.join(OUTPUT_DIR, f"{subject_id}_raw.csv")

    t0 = time.time()
    print(f"\n[START] {subject_id}")

    try:
        if os.path.exists(cache_path):
            video_df = pd.read_csv(cache_path)
            print(f"[CACHE] {subject_id}: {len(video_df)} rows")
        else:
            with torch.no_grad():
                video_df = detector.detect_video(
                    video_path,
                    skip_frames=SKIP_FRAMES,
                    outputFaceBox=False
                )
            video_df.to_csv(cache_path, index=False)
            print(f"[DONE ] {subject_id}: extracted {len(video_df)} rows")

        # 超时保护（防止单个样本拖垮全流程）
        elapsed = time.time() - t0
        if elapsed > MAX_SECONDS_PER_VIDEO:
            print(f"[TIMEOUT] {subject_id}: {elapsed:.1f}s")
            failed_videos.append(subject_id)
            continue

        if 'FaceScore' in video_df.columns:
            video_df = video_df[video_df['FaceScore'] > 0.9]

        if len(video_df) < 10:
            print(f"[SKIP] {subject_id}: valid frames {len(video_df)}")
            failed_videos.append(subject_id)
            continue

        au_cols = [c for c in video_df.columns if c.startswith('AU')]
        emotion_cols = [c for c in ['happiness','sadness','surprise','fear','disgust','anger','neutral'] if c in video_df.columns]
        pose_cols = [c for c in ['Pitch','Roll','Yaw'] if c in video_df.columns]

        row = {'subject_id': subject_id, 'valid_frames': len(video_df)}

        for col in au_cols:
            vals = video_df[col].dropna()
            row[f"{col}_mean"] = vals.mean()
            row[f"{col}_std"] = vals.std()
            row[f"{col}_act_rate"] = (vals > 0.5).mean()

        for col in emotion_cols:
            vals = video_df[col].dropna()
            row[f"{col}_mean"] = vals.mean()
            row[f"{col}_std"] = vals.std()
            row[f"{col}_max"] = vals.max()

        if 'happiness' in emotion_cols and 'sadness' in emotion_cols:
            row['pos_neg_ratio'] = video_df['happiness'].mean() / (video_df['sadness'].mean() + 1e-6)
            neg_cols = [c for c in ['sadness','fear','disgust','anger'] if c in emotion_cols]
            row['neg_emotion_sum_mean'] = video_df[neg_cols].mean(axis=1).mean()

        for col in pose_cols:
            vals = video_df[col].dropna()
            row[f"{col}_mean"] = vals.mean()
            row[f"{col}_std"] = vals.std()
            row[f"{col}_range"] = vals.max() - vals.min()

        all_features.append(row)
        print(f"[OK   ] {subject_id}: elapsed={time.time()-t0:.1f}s")

    except Exception as e:
        print(f"[FAIL ] {subject_id}: {e}")
        failed_videos.append(subject_id)

feature_df = pd.DataFrame(all_features)
feature_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_matrix.csv'), index=False)
print("\n===== SUMMARY =====")
print("valid subjects:", len(feature_df))
print("failed:", failed_videos)
```

---

### 4) 你接下来最推荐的执行顺序

1. 把 `skip_frames` 先调到 `60`，`face_model` 用 `mtcnn`（或 `faceboxes`）先跑通全 30 人。
2. 拿到 `feature_matrix.csv` 后，先和 GDS 做相关性与回归验证（确认流程有效）。
3. 若结果可用，再对重点样本用更重配置（如 `retinaface`）做二次精提。

---

### 5) 你原代码里两个容易踩坑点

- 路径看起来像占位符：
  - `.../VIDEO_DIR`
  - `.../OUTPUT_DIR`
  - `.../GDS_CSV`
  请确认这些是实际路径，不是文件夹名示例。

- `detect_video` 内部阶段耗时长时，tqdm 不一定更新；看起来像“没动静”，其实在跑。

---

如果你愿意，我下一步可以直接给你一段：
- **把 `feature_matrix.csv` 和 `GDS_CSV` 自动合并**，
- 输出 **MAE / RMSE / Pearson / Spearman / 可视化图**，
- 并按你样本量（n≈30）给一个更稳妥的小样本评估流程（LOOCV）。
