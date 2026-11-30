# ReelRank：自动生成电影排行视频

写好一份英文文案，运行一条命令，自动得到两个成品视频：

- `xxx_16x9.mp4`：横屏，用于 YouTube
- `xxx_9x16.mp4`：竖屏，用于 TikTok、Shorts

程序会自动完成：
0. （可选）用 DeepSeek 读懂你随手写的文案，自动拆分成每部电影的段落；
1. 去 TMDB 查电影信息（片名、年份、导演），去 OMDb 查 IMDb 评分和奥斯卡获奖情况；
2. 找到官方预告片并下载（1080p）；
3. 自动去掉预告片的黑边，挑出能用的镜头，避开片头 logo、结尾字卡和黑场；
4. AI 配音，并生成逐词高亮的字幕；
5. 在解说之间插入 2～4 秒的**电影原声台词**（画面和声音同步），开头还可以先放一句原声当"冷开场"；
6. 让混剪画面**跟着解说内容走**：解说说到直升机，画面就是直升机；
7. 按 ReelRank 的风格剪辑：杂志风格的片名卡和排名清单（Cormorant 斜体衬线、细线、巨大描边数字，文字从基线下方升起）、快节奏混剪、金色字幕；
8. 混音：背景音乐（自动避让人声）+ 预告片原声音效 + 处理过的配音 + 冲击音效；横屏版按 YouTube 标准 -14 LUFS，竖屏版按 TikTok 的习惯做得更响（-10 LUFS）。

---

## Windows 最简用法（推荐）

1. 先装 Python 3.11：https://www.python.org/downloads/ ，安装时**勾选 "Add Python to PATH"**。
2. 下载本项目：在 GitHub 页面点绿色的 **Code → Download ZIP**，解压到一个**没有空格、不含中文**的路径，比如 `D:\ReelRank`。会用 git 的话直接 clone 也行。
3. 双击 **`install.bat`**：会自动安装 ffmpeg 和所有依赖。第一次装 ffmpeg 后需要再双击一次。最后它会用记事本打开 `config.yaml`，把 key 填进去保存即可。
4. 写文案：复制 `episodes\war_too_real.yaml` 改成你的内容（用记事本或 VS Code 编辑，保存为 UTF-8）。
5. 把文案文件**拖到对应的图标上**：
   - `review.bat`：拖 .txt 文案，生成文案体检报告（修改建议）
   - `plan.bat`：拖**自由格式的 .txt 文案**（放在 `scripts` 文件夹），DeepSeek 会自动拆分、挑原声台词，生成一份剪辑计划 `episodes\xxx.yaml`，你打开检查、修改
   - `check.bat`：检查电影和预告片有没有找对
   - `preview.bat`：几分钟出几张静帧，检查排版
   - `make.bat`：生成成品，完成后自动打开 `output` 文件夹

> 在文案里写 Windows 本地路径时，用单引号或正斜杠，比如 `trailer_file: 'D:\Videos\spr.mp4'` 或 `trailer_file: D:/Videos/spr.mp4`。不要用双引号加反斜杠，YAML 会把它当成转义字符。

下面是命令行方式的详细说明（Mac 也适用）。

---

## 一、安装（只需要做一次）

### 1. 安装 Python 和 ffmpeg

**Mac：**
```bash
# 没有 Homebrew 的话，先去 https://brew.sh 按提示安装
brew install python@3.11 ffmpeg
```

**Windows：**
- Python：到 https://www.python.org/downloads/ 下载 3.11。安装时**一定要勾选 "Add Python to PATH"**。
- ffmpeg：打开 PowerShell，运行 `winget install Gyan.FFmpeg`，装完后重新打开 PowerShell。

检查是否装好：
```bash
python --version     # 应显示 3.10 或更高
ffmpeg -version
```

### 2. 下载项目并安装依赖

```bash
git clone https://github.com/cary123ppp/Movie-Recommendations.git
cd Movie-Recommendations
python -m pip install -r requirements.txt
```

可选：想让字幕高亮和语音对得更准，可以再安装 `python -m pip install faster-whisper`。

### 3. 填写 API key

把 `config.example.yaml` 复制一份，命名为 `config.yaml`，然后填入：

| 字段 | 从哪里拿 | 是否必需 |
|---|---|---|
| `tmdb_token` | themoviedb.org → Settings → API → **API Read Access Token**（很长的那串） | 必需 |
| `omdb_key` | omdbapi.com → API Key → FREE，key 会发到邮箱 | 推荐（用于 IMDb 评分和奥斯卡信息） |
| `deepseek_key` | platform.deepseek.com → API Keys | 推荐（拆分自由文案、挑选原声台词） |
| `voice.elevenlabs_key` | elevenlabs.io → 左下角头像 → API Keys → Create | 必需（默认用 ElevenLabs 配音） |

`config.yaml` 已经写在 `.gitignore` 里，**不会被上传到 GitHub**。

**配音设置：**
- 默认声音是"铁嗓旁白"（voice ID `k7UWtAf3INdUFD3oosvR`），语速约每秒 3.3 个英文词，接近中文电影解说的节奏，有力量但尾音干脆。想换声音的话，在 ElevenLabs 的 Voices 页面挑一个，把它的 Voice ID 填到 `elevenlabs_voice_id`。
- 句尾"喉音颤动"（气泡音）偏重时：把 `stability` 调高、`style` 和 `similarity` 调低，`speaker_boost` 保持关闭。
- 一期视频大约消耗 1,000～1,500 个字符。改了某段文案后，只有那一段会重新配音，不会重复扣字符。
- 不想用付费配音的话，把 `engine` 改成 `kokoro`，就会用免费的离线声音（第一次用时自动下载约 300MB 的模型）。

---

## 二、做一期视频（推荐流程：自由文案 → 剪辑计划 → 成片）

### 第 0 步（可选）：文案体检

把 `.txt` 文案拖到 `review.bat`（或运行 `python -m reelrank review scripts\xxx.txt`），几十秒后会在文案旁边生成 `xxx.review.md`，内容包括：综合评分、每段的词数和预计时长、过长的句子，以及按爆款写法给出的逐句修改建议（原句 → 建议改法 → 原因）。**程序不会改你的原文**，采纳哪条由你决定。

### 方式 A：随手写文案，让 DeepSeek 拆（推荐）

1. 在 `scripts` 文件夹新建一个 `.txt`，按你习惯写完整的英文文案。开场、每部电影、结尾之间空一行就行，参考 `scripts\war_too_real.txt`。
2. 想在某个位置插电影原声，就在那里写一个标记，例如：
   ```
   ...surrounded by hundreds of Taliban fighters on the high ground. [ORIGINAL: We hold this hill.] The battle plays out...
   ```
   程序会去预告片里找这句台词。不写标记的话，DeepSeek 会自动挑最合适的台词（每部电影最多 1 句，可在 config 里改）。
3. 运行 `python -m reelrank plan scripts\xxx.txt`（或把 txt 拖到 `plan.bat`）。它会：拆分文案 → 查电影 → 下载预告片 → 识别预告片里的台词 → 挑原声位置 → 生成 `episodes\xxx.yaml`。
4. 打开这份 yaml 检查一遍：片名和年份对不对、原声台词选得好不好（不喜欢就删掉那一条，或改成别的台词）。
5. 运行 `build`（或拖到 `make.bat`）出成品。

**原声片段在视频里的效果：** 解说停下，画面切到预告片里说这句台词的那个镜头，声音和嘴型同步，字幕用金色引号显示台词，背景音乐自动压低，2～4 秒后解说继续。

### 方式 B：直接写剪辑计划（yaml）

下面是 yaml 的格式说明，plan 生成的就是这种文件。

### 1. 写文案

复制 `episodes/war_too_real.yaml`，改成你的内容。格式如下：

```yaml
slug: horror_cant_sleep            # 输出文件名

hook:                              # 开场卡
  overline: "Horror Movies That Will"
  headline: "RUIN YOUR SLEEP"
  left:  ["FIVE FILMS", "RANKED BY FEAR"]
  right: ["WATCH WITH", "LIGHTS ON"]
  vo: "These five horror movies will ruin your sleep. Number one still haunts me."

films:                             # 排名从低写到高，按出场顺序
  - rank: 5
    title: "Hereditary"
    year: 2018                     # 写上年份，避免找错同名电影
    vo: "Number five. Hereditary. ..."
  # ... 一直写到 rank: 1

outro:
  question: ["Which One", "SCARED YOU MOST?"]
  vo: "Which one scared you the most? Tell me in the comments, and follow for more."
```

**文案建议：**
- 每部电影的 `vo` 以 "Number X. 片名." 开头，片名卡出现时正好念到。
- 每部电影写 50～70 个英文单词，大约 15 秒。整期 4～6 部电影，正好 1～2 分钟。
- 数字最好用英文单词写（例如 "Thirteen Hours"），AI 读起来更自然；年份可以直接写数字。

### 2. 先检查电影和预告片是否找对

```bash
python -m reelrank check episodes/horror_cant_sleep.yaml
```

会列出每部电影的年份、导演、评分、获奖信息和预告片链接。如果有找错的，可以在文案里手动指定（见下面的"微调选项"）。

### 3. 先出几张静帧看看（约 3～5 分钟）

```bash
python -m reelrank build episodes/horror_cant_sleep.yaml --preview
```

在 `output/` 文件夹里会生成几张关键画面的截图，用来快速检查排版。

### 4. 生成成品视频

```bash
python -m reelrank build episodes/horror_cant_sleep.yaml
```

成品输出到 `output/` 文件夹。一期 1～2 分钟的视频，普通电脑大约需要 15～30 分钟。
- 只要横屏：加 `--only h`
- 只要竖屏：加 `--only v`

再次运行时，已经下载的预告片和已经生成的配音会直接复用，只有改过的文案会重新配音。

---

## 三、微调选项（写在某部电影下面）

| 选项 | 作用 | 例子 |
|---|---|---|
| `tmdb_id` | 找错电影时，直接指定 TMDB 编号 | `tmdb_id: 857` |
| `trailer_url` | 换一个 YouTube 预告片 | `trailer_url: https://www.youtube.com/watch?v=...` |
| `trailer_file` | 使用本地视频文件 | `trailer_file: ~/Downloads/spr.mp4` |
| `use_range` | 只从预告片的这段时间里取镜头（单位：秒） | `use_range: [10, 120]` |
| `exclude` | 跳过某几段（比如有字幕或不好的镜头） | `exclude: [[45, 52], [80, 84]]` |
| `hero_at` | 指定这部电影开场"高光镜头"（片名出现时的画面）用预告片第几秒 | `hero_at: 63.5` |
| `tagline` | 片名下面的一句金色卖点（plan 会自动生成） | `tagline: "Six Men. One Endless Night."` |
| `movie_file` | 用你电脑上的电影正片做画面素材（镜头更多、更不重样）；原声台词仍从预告片里取 | `movie_file: D:/Movies/BlackHawkDown.mkv` |
| `moods` | 每句话的节奏：`action` 快切 / `info` 中速 / `tension` 慢 / `emotion` 最慢（默认由 DeepSeek 自动判断） | `moods: [info, info, action, action, emotion]` |
| `pause_after` | 在第几句后让解说停下、放一段原声，长度按那段原片自动定（默认自动选，每部至少一处） | `pause_after: [4]` |
| `hardsubs` | 预告片自带硬字幕默认保留；写 `true` 才会裁掉画面底部的字幕（画面会被放大） | `hardsubs: true` |
| `logo` | 预告片角落的台标默认保留；写 `true` 才会抹掉 | `logo: true` |
| `fact` | 片名卡右侧的信息（默认根据奥斯卡信息自动生成） | `fact: ["TRUE STORY", "BENGHAZI, 2012"]` |
| `director` / `imdb` / `year` | 手动覆盖自动查到的信息 | `imdb: 8.6` |
| `originals` | 原声台词。`[]` = 这部不要原声；只写 `quote` 会自动在预告片里找 | `originals: [{quote: "Earn this.", after_sentence: 4}]` |

整期的开场原声写在最外层：`cold_open: {film: 1, quote: "Earn this."}`；不要开场原声就写 `cold_open: false`。

---

## 四、多个账号

每个账号复制一份 `config.yaml`，改 `brand.name`，例如 `FRIGHTRANK`。运行时指定用哪个配置：

```bash
python -m reelrank build episodes/xxx.yaml --config config_horror.yaml
```

建议不同账号再换一个配音声音（`kokoro_voice`，例如 `am_adam`、`bm_george`），避免平台判定为批量重复内容。

背景音乐：把免版权音乐（例如 YouTube 音频库里的）路径填到 `music:`，程序会在有人声时自动压低音乐音量。

**背景音乐：** 在 `config.yaml` 里填 `music_dir: D:/BGM`（你的音乐文件夹）。每期由 DeepSeek 根据主题从文件名里挑一首，没填 DeepSeek key 时按关键词挑，例如"史诗/震撼/预告/燃"。程序会自动检测节拍，让剪辑点卡在节拍上，并把音乐最高潮的段落对准第 1 名出场。想指定某首，就在文案的 yaml 最上面写 `music: 破晓微光`（写文件名的一部分就行）。

**节奏：** 画面按"段"取素材：每句解说配预告片里连续的一段（保留预告片自己的剪辑和声音），一句话换一段。讲爆炸、冲突时一段约 1.7 秒，讲背景信息约 2.4 秒，紧张对峙和情感更长；越靠近第 1 名整体越快。不会出现半个镜头的闪帧，黑场、淡出、片厂标志和预告片自带的字卡会被自动跳过。

**原声爆点：** 每部电影至少有一处（解说长的有两处），解说停下，画面换到预告片里冲击力最强的一段（按枪声、爆炸的瞬态和低频判断，不是单纯挑最响的），原声推到最大、音乐几乎撤掉，然后解说接着讲。停多久不是固定值，而是由那一段原片决定（1.4–3.6 秒）：程序优先选在声音落下或预告片自己的剪辑点上自然结束的片段，不在爆炸半截切断；动作句后的偏短，紧张和情感句后的偏长，第 1 名再多给一点。找到的原声台词也算一处。每部片开头也先放约 1 秒原声，解说再进来。

**混音：** 每支预告片的声音先统一响度，再进混音。解说时原声分三个频段处理：只有和人声重叠的中频（220 Hz–4.5 kHz）压低，爆炸的低频轰鸣和枪声的高频脆响几乎不动，所以解说清楚、原声照样震。最后的母带是先测响度、再加增益和限幅器，不再用会把动态压平的自动响度处理。

**艺术大标题：** 每部电影中段，程序会找一个最亮、最激烈的镜头（通常是爆炸），在那一帧闪白、溅火星，同时浮出手写体的英文大片名。

**混音方式：** 解说、电影原声、背景音乐三层始终同时存在，只是音量随时间变化：有解说时，电影原声压到约 -14 dB、音乐也压低，配音本身再提高约 2 dB，爆炸等突然的巨响会被压住，不会盖过人声；句子之间和没有解说的地方，电影原声和音乐都恢复到全音量；播放原声台词时，音乐再压低一些。想调这几个比例，改 `reelrank/pipeline.py` 开头的 `STEM_UNDER_VO`、`MUSIC_UNDER_VO` 等数值即可。

**config.yaml 里的相关开关：**
```yaml
originals:
  auto: true        # 没写标记时，让 DeepSeek 自动挑原声
  per_film: 1       # 每部电影最多几段原声，0 = 不要
  cold_open: true   # 开头先放一句原声
semantic_shots: true  # 混剪画面跟着解说内容走（第一次运行会下载约 600MB 的 CLIP 模型）
```

---

## 五、常见问题

- **预告片下载失败**：先运行 `python -m pip install -U yt-dlp` 更新下载工具（YouTube 经常改版）。还不行的话，就自己下载视频，用 `trailer_file` 指定本地文件。
- **某个镜头里有字幕或片名字卡**：程序会自动跳过字卡、自动裁掉硬字幕；漏掉的用 `exclude` 把那几秒排除掉。
- **字幕高亮和声音对不齐**：ElevenLabs 会返回每个字的精确时间，字幕本来就是对齐的。如果用的是 Kokoro，可以安装 `faster-whisper` 改善对齐。
- **原声台词找不到**：确认那句台词真的出现在预告片里（不是正片），可以用 `trailer_url` 换一个更长的预告片。
- **ElevenLabs 报错 401 / 402**：401 是 key 填错了；402 是本月字符额度用完了。

---

## 六、版权提醒

预告片和电影画面的版权属于片方。这个工具的剪法（短镜头、加上自己的解说和点评、配原创图形）属于常见的影评或推荐类二创，但平台仍然可能对个别片段发起版权认领。建议：
- 不要用整段的长镜头；
- 解说要是你自己的观点；
- 背景音乐只用免版权音乐。

---

## 项目结构

```
reelrank/
  review.py     文案体检
  beats.py      每句话的节奏标注与戏剧性停顿
  music.py      背景音乐挑选、节拍和高潮检测
  planner.py    DeepSeek 拆分自由文案
  dialogue.py   预告片台词识别、原声挑选与剪切
  semantic.py   画面与解说内容匹配（CLIP）
  llm.py        DeepSeek 接口
  movies.py     TMDB / OMDb 查询
  trailer.py    预告片下载、黑边检测、镜头挑选
  voice.py      配音（Kokoro 免费 / ElevenLabs）和字幕时间轴
  pipeline.py   时间线、素材剪切、混音、导出
  render.py     画面渲染（片名卡、混剪版式、字幕）
  ornament.py   麦穗和星星
assets/fonts/   字体（Cormorant Garamond、Cinzel、Montserrat 等，均为 SIL 开源字体协议）
scripts/        自由格式文案（.txt）
episodes/       剪辑计划（.yaml）
```

## 中文配音版

文案写中文就行，程序会自动识别：按中文标点断句，字幕一次显示一句半句（最多 14 个字），当前读到的字标金色。画面上的花字（片名卡、标语、排名清单）照样用英文，写在 `title`、`tagline`、`hook`、`outro` 里。

- **配音：** 用同一个 ElevenLabs 音色就能说中文。想单独给中文版换音色或语速，在节目文件里加
  ```yaml
  voice:
    elevenlabs_voice_id: "<音色 ID>"
    speed: 1.12
  ```
- **字体：** Windows 自动用微软雅黑粗体。想换字体，在节目文件里加 `cjk_font: C:/Windows/Fonts/你的字体.ttf`。
- **原声台词的中文字幕：** 在 `originals` 里加 `caption`，例如 `{quote: "Welcome to Benghazi.", caption: "欢迎来到班加西", after_sentence: 2}`。

### 语速和停顿

有些声音句子之间停得太久，可以在 `voice` 里加这几项（英文、中文都能用）：

```yaml
voice:
  speed: 1.15        # ElevenLabs 自己的语速（0.7–1.2）
  max_pause: 0.26    # 句号后的停顿最多留多少秒
  max_comma: 0.13    # 逗号后的停顿最多留多少秒
  tempo: 1.08        # 生成后再整体加速，音调不变（1.0 = 不加速，建议不超过 1.15）
```

### 配音自动检查（不懂这门语言也能放心）

每一段配音生成后，程序会用语音识别把它听写回文字，和文案逐字对比（有 ElevenLabs key 时用 ElevenLabs 的识别，否则用本地 Whisper）。对不上的地方超过阈值（中文 3%，英文、西班牙语 5%，数字的读法不算）就自动重新生成，最多重来 2 次，留最好的一版。最后在 `cache/work/<节目名>/voice_check.md` 写一份中文报告：每段「应该说什么 / 听到了什么 / 哪里对不上 / 哪里在句子中间停顿」。控制台最后会打印一行 `voice check: 18/18 takes match the script`。

项目固定只用 ElevenLabs 的 **v4 模型**（`eleven_v4`），配置里写别的模型会被忽略。v4 在中文和英文上读音都最准（multilingual v2 会把「猎人」读成「戏人」）。v4 停顿偏长，程序默认会收紧：英文、西班牙语 `max_pause 0.28 / max_comma 0.14 / tempo 1.15`，中文 `0.28 / 0.15 / 1.12`；在 `voice` 里写这几项可以覆盖。

## 新流程：给一篇文案，素材反过来改稿（推荐）

1. 把文案放进 `scripts/`，对 Codex 说：「按 CODEX.md，用 scripts/xxx.txt 做一期英文版」（或中文版 / 西语版）。
2. Codex 会：`python -m reelrank gather` 下载每部片的多支官方预告片和片段、剧照、字幕并切好镜头 → 看缩略图表给每个镜头写描述 → 按 `docs/style.md`（对标大雄探片的写法）对照素材改稿，给每句话指定镜头 → `python -m reelrank storyboard` 检查 → `build` 出片 → 汇报。
3. 改稿记录在 `materials/<名字>/rewrite_log.md`，配音检查在 `cache/work/<名字>/voice_check.md`。

节目文件里每部片可以写 `shots:`，指定每句话用哪些镜头 / 剧照（编号来自缩略图表，`V2-005@1.5` 表示从该镜头第 1.5 秒开始，第 0 号是片名卡画面）。没写的句子由程序自动挑。

### 原片画面不改尺寸

预告片画面默认原样放进成片：不裁切、不放大、不推拉。比例和成片不一样时（比如电影宽银幕）补黑边。竖屏版每一段都是完整的 16:9 画面带；开头和结尾的背景是同一画面的模糊版，中间是完整原片。分析镜头时程序会在内部忽略黑边，只用于判断，不影响画面。

想要缓慢推拉的动感，在节目文件顶层写 `push: true`。
