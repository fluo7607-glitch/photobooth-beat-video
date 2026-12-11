# 拍贴机卡点视频 · Last Christmas

上传一段 10–15 秒、包含四个定住动作的视频，让豆包工作按本仓库做成：跟歌词做动作 → 闪白 → 复古拍贴照片 → 四连拍照片条。适合单人或多人。普通用户只需准备视频，AI 助手运行脚本并生成照片。

**给 AI 助手的一句话：**

> 下载 <仓库地址>，按 SKILL.md 把我上传的视频做成拍贴机卡点视频，检查四张照片的脸和手，交给我带音乐版和静音版成片、照片条和四张照片。

`<仓库地址>` 请替换为实际发布地址；此目录本身没有创建远程仓库。豆包工作须有电脑文件操作、Python 执行及图片生成能力；其他具备这些能力的 AI 助手也能用。

## 先这样拍

手机架远 1–1.5 米、后置摄像头，拍到胸口或腰部以上、头顶留空；正脸，光线亮。外放《Last Christmas》跟做：

| 歌词 | 动作建议 |
|---|---|
| Once bitten | 手指点唇或点脸 |
| and twice shy | 捂脸 |
| I keep my distance | 往外推手 |
| but you still catch my eye | OK 手势挡眼 |

每个动作定住约 1.5 秒，手、头发都留在画面内。多人左右站近一点，确保居中裁成 9:16 后还在画面内。不要把脸贴近镜头，否则没有放照片的空间。

## 安装（助手执行即可）

需要 Python 3.9+，macOS 或 Windows。只依赖 numpy、OpenCV 4.x、Pillow、imageio-ffmpeg；后者自带 ffmpeg，**无需另外装 ffmpeg**。所有命令在仓库目录运行，路径有空格或中文时加引号。

macOS 终端：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python photobooth.py analyze --video "/视频目录/输入.mp4" --out "/任务目录/work"
```

Windows PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe photobooth.py analyze --video "C:\视频\输入.MOV" --out "C:\任务\work"
```

无需激活环境或更改 PowerShell 执行策略。下文 `python` 均指这个虚拟环境里的 Python。安装失败可执行：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

缺 pip 时先 `python -m ensurepip --upgrade`。没有 Python 则先安装 Python 正式版本。脚本不在启动时偷偷安装依赖。

## 制作三步

### 1. 找动作截图

```bash
python photobooth.py analyze --video "输入.mp4" --out "work"
```

生成四张 `work/frames/pose1.png`…`pose4.png`，以及每动作三个候选的 `work/candidates.jpg`（标原视频秒数、星号是最佳帧）和 `work/analysis.json`。候选图只供检查，不是成片。

自动方法：灰度小图逐帧比较前后各两帧的平均绝对差，Laplacian 方差衡量清晰度；从低动作量持续至少约 0.2 秒的静止段中，跳过开场静止，按时间选前四段（相隔至少约 0.8 秒）。阈值从动作量的第 20 百分位开始，不足四段则逐步放宽到第 40 百分位。段内综合稳定、清晰度与正脸数量，辅以眼睛检测过滤被误认成脸的手部。它不能识别手势含义，片尾发呆也可能入选，必须看候选图。

需要纠正时用原视频秒数重跑（示例值不是所有视频通用）：

```bash
python photobooth.py analyze --video "输入.mp4" --out "work" --poses 1.65,3.2,5.6,7.2
```

重新分析后，按新截图重新生成对应照片。生成照片前检查 `analysis.json` 的 `timeline_feasible` 为 true；false 时先修正 warnings 中的间隔问题。可在 analyze 时用 `--song` 预检另一首歌。自动分析不足四段时不产生候选图，需要查看原视频手动选时间。

### 2. 用 AI 生成四张照片

让豆包对四张截图分别使用 [完整提示词](prompts/photo_prompt.md)，保存到 `work/photos/1.png`…`4.png`。每张都并排核对原图：所有人的脸、眼镜、手指数量/长短/弯曲角度和手势必须一致。失败只重做那张，首次后最多重试 3 次；仍不对就换更清楚的候选截图。AI 不能保证手部准确，不能跳过核对。

### 3. 导出成片和照片条

```bash
python photobooth.py render --video "输入.mp4" --work "work" --out "成片.mp4"
python photobooth.py strip --work "work"
```

得到 1080×1920、30fps、H.264/yuv420p MP4，以及 `work/strip.png`。成片默认 10.9 秒：四句 8.9 秒加结尾 2 秒。自动处理横屏、竖屏与 iPhone MOV 旋转信息，居中裁切填满 9:16。原视频不修改。

默认一次同时输出两版视频、一份 `成片.render.json`（记录两个输出路径、音频来源、源时间映射、停住、速度、照片位置、警告）和一份 `成片_关键帧/`（540px 宽 JPG）：

- `成片_带音乐.mp4`：使用技能自带的 `songs/last_christmas.mp3`，从音频 0 秒对齐，按成片长度截断并在最后 1 秒淡出（AAC 192k），**可直接发布**。
- `成片_静音.mp4`：无音轨版，**用于在小红书曲库自己配乐**（选《Last Christmas》，将音频起点对准 Once 起唱前约 0.5 秒；小红书曲库和不同翻唱的速度、起点可能不同，需要校准）。

助手交付时还会一并整理 `work/strip.png` 照片条和 `四张照片/`（`照片1.png`–`照片4.png`）。应看成片与关键帧后再发布。

如要替换自带音频或只输出静音版：

```bash
# 用自己的音频替换自带音频（仍输出静音版和带音乐版）
python photobooth.py render --video "输入.mp4" --work "work" --out "成片.mp4" --music "我的音乐.mp3" --song last_christmas --year 2026

# 只输出静音版（成片_静音.mp4）
python photobooth.py render --video "输入.mp4" --work "work" --out "成片.mp4" --no-music
```

音频短则末尾补静音，长则裁到成片长度并结尾 1 秒淡出；不混入原视频声音。使用自定义音频时请自行取得授权；仓库不含参考视频或人物素材。

## 时间与版式

[songs/last_christmas.json](songs/last_christmas.json) 记录短歌词、卡点时间并关联自带音频 [songs/last_christmas.mp3](songs/last_christmas.mp3)。成片 0 秒对应 Once 前 0.5 秒；闪光白色峰值在 1.0、3.2、6.0、7.7 秒，动作最佳帧对齐峰值。30fps 下时间会取整到最近一帧。

动作之间先在前一最佳帧保持彩色短暂停住（最多 0.8 秒），不够再放慢过渡（不低于 0.75 倍）。间隔太长先加速（不超过 1.6 倍），仍不够从过渡中间剪掉。开头选择合适源起点；不足则第 0 帧补停。末尾继续播放到片尾，不够则停最后一帧。约束下无法填满的极短动作间隔会报错，不会无限定格。

闪白为峰值前 0.05 秒从 0 升到 85%，后 0.25 秒降回 0；照片峰值时开始，在 0.15 秒内由 92% 放大到 100% 并淡入，完整显示 1 秒，再 0.15 秒淡出。无快门声。

每个动作只对拍照那一帧（动作最佳帧，即闪光峰值对应的源视频帧）做人脸检测（正脸、眼睛和侧脸），不把照片显示期间后续的人脸移动范围纳入布局。照片水平居中，宽默认画面 33%（1080px 下为 356px）、3:4、6px 米色边框与轻投影，放在最低下巴下约 60px，底不低于 H−340。放不下时先上移，将最低下巴与照片顶边的间距从默认 60px 按所需像素逐步压到 0，不能盖住脸；仍放不下才逐像素缩小宽度，最小 30%（324px），保持零间距；再放不下则省略该次弹出照片并在 JSON 记 warning，结尾仍保留四张照片。检测不到脸则用 y=0.53H；Haar 对遮脸/侧脸可能漏检，必须人工核对拍照帧与关键帧。此规则保证的是拍照时刻的避脸布局，后续人物可能移入照片区域。

字幕由 Pillow 绘制，英文约 64px 中粗、中文约 40px，英文中心 y=380、中文下一行，长句自动缩小以避右侧 120px。字幕不进入底部 480px；照片使用单独的底部 340px 规则。结尾背景压暗 50%，居中照片条高约 75% 画面。照片条页脚为深棕手写感 “Merry Christmas 2026”，年份可调。结尾照片条适用居中展示版式。

## 字体与问题排查

使用系统字体，不附商业字体文件。Mac：PingFang/Helvetica，Windows：微软雅黑/Arial；页脚优先 Bradley Hand/Segoe Print。也可指定有权使用的字体：

```bash
python photobooth.py render --video "输入.mp4" --work "work" --out "成片.mp4" --font "英文字体.ttf" --cjk-font "中文字体.ttc" --hand-font "手写字体.ttf"
```

- 找不到四段：用 `--poses` 指定；或重拍并定住动作。
- 找错手势：看候选，不要只看分数。分析不是手势识别。
- 脸被盖/照片消失：看 `.render.json` 的 `warnings`，换远一点的构图；正脸检测不是可靠的遮挡分割。
- 中文乱码：指定实际可用的中文字体。缺字体会清楚报错。
- 分析文件不匹配：重新分析当前视频；脚本校验视频 SHA256。
- 编码或音频报错：检查源文件完整、磁盘空间、输出目录可写，先用 `--no-music` 试静音版。`imageio-ffmpeg` 选择自带 ffmpeg，也支持其标准 `IMAGEIO_FFMPEG_EXE` 环境变量指定系统二进制。
- Windows 路径：使用引号，不需要类 Unix 命令。CPU 渲染可能花几分钟，以终端进度为准。

添加歌曲：复制现有 JSON 到 `songs/新名字.json`，设置四行 `lines`、四个递增 `flash_times`、`lyrics_end`（可选设置 `"audio"` 指向 `songs/` 下的音频文件，不设则只输出静音版并提示 warning）；`--song 新名字`。片尾固定 2 秒。校准必须对实际录音试听，脚本不会听歌自动找词。

## 开发与许可

```bash
python -m unittest discover -s tests
```

代码与原创文档采用 [MIT](LICENSE)。歌曲歌词与名称不因本项目而转让版权，歌词仅作本模板的同步标记；依赖和运行时系统字体各遵循原许可。不要将私人素材、照片和个人音频提交到公共仓库。项目在 macOS 实测，Windows 使用标准库路径和子进程接口设计，仍需 Windows 真机验证。

歌曲片段版权归原权利人，仅供个人制作卡点视频，权利人要求时会删除。
