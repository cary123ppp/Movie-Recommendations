# 用一篇文案做一期视频（给 Codex 的工作说明）

用户会给一篇文案（`scripts/<名字>.txt`，中文或英文都可能），并说明要做的语言（默认**英文**，ReelRank 是英文频道；用户说中文版 / 西语版就做对应语言）。你的任务是从文案一路做到成片，**中途不需要等用户确认**。

总流程：**下载素材 → 看素材写描述 → 对照素材改稿并定镜头 → 检查 → 渲染 → 汇报**。

开始前先 `git pull`。不要修改 `reelrank/` 里的代码；遇到程序报错，把完整报错写进汇报。

**成片必须用 `python -m reelrank build` 渲染。不要自己写剪辑、拼接或渲染脚本**（片名卡、字幕、混音、切点对齐、去台标、防闪帧这些都在项目里，自己写的脚本会全部绕过）。项目做不到的事，停下来在汇报里说明，而不是另起炉灶。

---

## 第 1 步：下载并整理素材

```
python -m reelrank gather scripts/<名字>.txt
```

它会：
- 用 DeepSeek 读出片单，写到 `materials/<名字>/films.json`。**先打开检查片名和年份**；有错就直接改这个文件，然后重新运行 gather（已下载的不会重下）。
- 每部片下载最多 4 支官方预告片 / 片段（来自 TMDB 的官方视频列表）、最多 16 张剧照、英文字幕；切镜头，去掉黑场、淡出、片厂标志、字卡。
- 输出：
  - `materials/<名字>/materials.json`：每个镜头的编号、来源、时间、长度、声音冲击力 `impact`（越大越炸）、镜头里说的话 `said`；每张剧照。
  - `materials/<名字>/sheets/r<名次>_<页>.jpg`：缩略图表。每格是一个镜头：左上是编号和长度（`LOUD` = 声音冲击力强），大图是镜头中间，下面三张小图是开头 / 中间 / 结尾。剧照标 `still`。
  - `materials/<名字>/descriptions.json`：每个镜头一行，等你填。

某部片素材特别少时，可以在 `films.json` 里给那部片加 `"videos": ["本地视频路径", ...]` 或 `"stills": [...]` 再运行一次。

## 第 2 步：看素材，写描述

逐张打开 `sheets/` 里的缩略图表，给 `descriptions.json` 里**每个镜头**写一句简短的英文描述：

- 写清楚：**谁 / 在做什么 / 在哪 / 景别 / 强度**。例：`"night, wide: helicopter hit by RPG spinning over rooftops, huge"`、`"close-up: exhausted soldier wiping blood off face, quiet"`。
- 镜头中途换了画面（看下面三张小图），就写成 `"A ... then B ..."`。
- 不能用的写 `"SKIP: logo"` / `"SKIP: text card"` / `"SKIP: black"` 等。
- 有 `said` 的镜头，描述里注明 `(line: "...")`。

## 第 3 步：对照素材改稿，并给每句定镜头

先读 `docs/style.md`（ReelRank 的解说风格），再逐句处理用户文案。

**改稿规则：**
1. 每一句先判断：
   - ✅ 素材里有画面对得上 → 原句保留。
   - 🟡 氛围 / 评价句，任何合适的激烈或情绪画面都能配 → 原句保留。
   - ❌ 讲了一个具体情节，但素材里没有 → **改写**：意思尽量保留，改成素材里看得到的东西；或改成能用剧照、数字、地点撑住的说法；实在不行就删掉，用别的句子补足长度。
2. 用户的观点、排名、评价、结构**不动**；只改有问题的句子，不为改而改。
3. 不编造：数字、年份、人名、获奖、票房只能来自用户文案或 `materials.json`。用户文案里的说法和资料冲突时，以资料为准并在改稿记录里写明。
4. 按 `docs/style.md` 润色到 ReelRank 风格（开场钩子、每部片的结构、排比、第二人称、收尾金句、ReelRank 署名）。篇幅按 style.md 第 5 节控制。
5. 目标语言和文案语言不同时（例如中文文案做英文版）：按 style.md 第 7 节**改写成地道英文**，不是逐字翻译。
6. 每部片至少安排一个「原声爆点」：在某句之后让解说停下，放一段原片声音。选在下一段画面是 `LOUD` 镜头的句子后面，写进 `pause_after`。
7. 原片台词：`said` 里有短（≤10 个词）而有力、和讲述呼应的台词，可以写进 `originals`（每部最多 1 句）。

**定镜头规则：**
- 每部片的第 0 号位置 = 片名卡出现时的画面（每部片开头约 2 秒）：选这部片最有冲击力、最好看的一个镜头。第 1 句（「第几名，片名」）通常就在这 2 秒里读完，不用再给它配镜头。
- 之后每一句配 1–3 个镜头，按描述和句意匹配：
  - 动作 / 数字句配 `LOUD`、动作强的镜头；
  - 情感句配特写、安静的镜头；
  - 背景、事实句可以配剧照（`P01`…）。
- 同一部片里一个镜头只用一次。
- 想从镜头中间开始用，写成 `V2-005@1.5`（从第 1.5 秒开始）。
- 实在没有合适的就不写，程序会自动挑（自动挑的画面不保证对得上，尽量少用）。

## 第 4 步：写节目文件

写 `episodes/<名字>.yaml`：

```yaml
slug: <名字>
materials: materials/<名字>
language: en                 # en / zh / es，决定配音检查和默认语速
music: 预告片热血激燃         # BGM 文件名里的一部分（可省略，程序自动选）
hook:
  overline: 10 War Movies Every Man    # 开场大字（英文，3-5 词）
  headline: Must Watch                  # 开场主标题（1-3 词）
  left: [TEN FILMS, PURE ADRENALINE]    # 两组小字，每行最多 3 词
  right: [NO FILTERS, NO PLOT ARMOR]
  vo: <开场解说>
films:
- rank: 10
  title: Warfare                        # 英文片名（画面上显示的）
  year: 2025
  tagline: No Filter. No Heroes.        # 片名卡标语，2-6 个英文词
  fact: [TRUE STORY, "RAMADI, 2006"]    # 可选，两段小字；不写就用获奖信息
  vo: <这部片的解说，整段，句号分句>
  originals: [{quote: "Welcome to Benghazi.", after_sentence: 3}]   # 可选
  pause_after: [5]                       # 在第几句后放原声爆点
  shots:                                  # 句子编号 -> 镜头编号（第 0 号 = 片名卡画面）
    0: [V1-012]
    1: [V1-003, V2-007]
    2: [P04]
    3: [V1-020@0.8, V1-021]
outro:
  question: [Which One, Hit You Hardest?]
  vo: <结尾解说>
```

写完运行：

```
python -m reelrank storyboard episodes/<名字>.yaml
```

它会列出每部片的句子编号和配的镜头，标出写错的镜头编号（`UNKNOWN`）和句子数对不上的地方。**必须显示 OK 再往下走。**句子编号以这里列出的为准（程序按句号 / 问号 / 感叹号分句）。

另外写一份改稿记录 `materials/<名字>/rewrite_log.md`：每处改动写「原句 → 新句 → 原因」。用户不需要看，是以后调项目用的。

## 第 5 步：渲染

```
python -m reelrank build episodes/<名字>.yaml
```

（或把 yaml 拖到 `make.bat` 上）。配音会自动做听写检查，报告在 `cache/work/<名字>/voice_check.md`。

## 第 6 步：检查并汇报

- 打开成片看几处：每部片的片名卡、原声爆点、结尾排名清单。
- 看 `voice_check.md`：有 ⚠️ 的段落，在汇报里列出来。
- 导出 360p 预览：
  `ffmpeg -i output/<名字>_16x9.mp4 -vf scale=-2:360 -c:v libx264 -crf 26 -c:a aac -b:a 128k output/<名字>_16x9_360p.mp4`
- 汇报（中文，简短）：
  - 成片时长；
  - 改了几句（举两三个例子）；
  - 每部片的素材量；
  - 配音检查结果；
  - 你注意到的问题。
