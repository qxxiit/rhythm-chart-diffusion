# Audio-Conditioned Discrete Diffusion for Rhythm Game Chart Generation

*POSTECH UGRP 2026. Draft of 12 December 2026. The main blind playtest is still running; its result is marked "pending".*

## Abstract

We generate rhythm-game charts from audio with masked discrete diffusion. A chart for osu!mania 4K is written as a grid: time in steps of 1/12 beat, four lanes, and five tokens (empty, tap, and the start, body and end of a long note). A Transformer with 7M parameters learns to fill in hidden cells of this grid while it listens to the song. To generate a chart we start from a fully hidden grid and fill it in over 128 steps.

We judge the result by one question: can a chart be told from the human-made chart of the same song? A classifier trained to tell them apart, the discriminator, still can. Its AUC is 0.866 on 281 test songs, where 0.5 would mean it cannot. The step that helps most is to draw each 8-bar window four times and keep the draw the discriminator finds most human-like (0.922 to 0.855). Pushing average statistics toward human values did not help. A blind playtest with 30 players is under way. All training and generation ran on one laptop.

## 1 Introduction

In a rhythm game, notes fall down lanes in time with a song and the player hits them. The layout of the notes is a *chart*. People write charts by hand, which takes hours per song. We want a model that turns an audio file into a chart that can be played.

Earlier learned generators are of two kinds. Autoregressive models write a chart note by note, from left to right [1, 2]. They only see what came before, so they cannot rewrite the middle of a chart. Continuous diffusion models produce real numbers and round them to notes [3]. Rounding loses precision, and the result can break the chart format, for example with a long note that never ends.

A chart is discrete, so we use a diffusion model that works on discrete tokens directly [4, 5, 6]. It is trained like BERT [8]: hide some cells, then predict them. This gives three practical benefits. There is no rounding step. The rules of the chart format can be enforced during generation. Any part of a chart can be hidden and generated again without retraining.

This paper contributes:

1. a masked-diffusion chart generator for osu!mania 4K that trains in about 3 hours on a laptop (Section 2);
2. an evaluation built on telling charts apart, with checks of what the discriminator can and cannot see (Section 3);
3. findings on where generated charts differ from human ones (Section 5).

We did not run an autoregressive baseline, so we do not claim that diffusion is better. Our charts can still be told from human ones.

## 2 Method

Figure 1 shows the whole system. Sections 2.1 to 2.4 describe the model, and Section 2.5 what is built around it.

![The system](figs/fig1_system.png)

*Figure 1. From an audio file to a chart. Inputs become features on the beat grid. Each 8-bar window is drawn four times and a discriminator keeps one draw. Passes then edit the whole song.*

### 2.1 A chart as a grid

One beat is divided into 12 cells. This fits both quarter-type and triplet rhythms: in our data 97.4% of notes lie within 5 ms of this grid, against 95.4% for a 1/16-beat grid. Each cell in each of the four lanes holds one of five tokens: empty, tap, long-note start, long-note body, long-note end. The model works on windows of 8 bars, which is 384 rows by 4 lanes.

### 2.2 Training: hide and restore

For each training window we draw a ratio $\gamma$ between 0 and 1 and hide each cell with probability $\gamma$. The model sees the partly hidden grid $x_\gamma$, the audio $a$ and the conditions $c$, and predicts the original token $x_0$ of every hidden cell. The loss is the cross-entropy on the hidden cells, weighted by $1/\gamma$ so that every ratio counts equally [6]:

$$
\mathcal{L} = \mathbb{E}_{\gamma \sim U(0,1)} \left[ \frac{1}{\gamma} \sum_{n \,\in\, \text{hidden}} -\log p_\theta \left( x_0^{(n)} \mid x_\gamma, a, c \right) \right]
$$

![Hiding and restoring cells](figs/fig2_masking.png)

*Figure 2. One bar as a token grid (a hand-made example). Reading down is training: cells are hidden at random and the model learns to restore them. Reading up is generation: starting with every cell hidden, a few cells are fixed per step.*

### 2.3 Model

The model is a Transformer with 6 blocks of width 256 and 6.95M parameters (Figure 3). Its inputs are:

- the partly hidden grid;
- the audio as a log-Mel spectrogram (80 bands), plus four separated stems (drums, bass, vocals, other) from a source separator [9], 16 bands each. The audio is aligned to the grid, 4 audio frames per cell;
- the target difficulty (the game's star rating, SR) and the tempo;
- six numbers that describe the chart's style: the share and length of long notes, the rates of jacks, trills and stairs (three kinds of lane movement), and the share of chords. Section 5.2 explains why these are inputs.

The output is, for every cell, the probability of each of the five tokens. The model needs no time-step input, because the share of hidden cells already tells it how far generation has come [7].

![The denoiser](figs/fig3_denoiser.png)

*Figure 3. The model. Each input becomes one vector of 256 numbers per row. The sum passes through six Transformer blocks and leaves as five scores for every lane of every row.*

### 2.4 Generation

Generation starts with every cell hidden. At each step the model predicts all cells, and a few of them, picked at random, are fixed. This repeats for 128 steps, with few cells fixed at first and more toward the end (a cosine schedule [5]).

When a cell is fixed, tokens that would break the long-note format next to an already fixed neighbour are forbidden. A long-note start must be followed by a body or an end, and nothing else may be. So every generated chart is valid.

A song is generated window by window. Each new window keeps the last 2 bars of the previous one and fills 6 new bars.

### 2.5 The system around the model

Three additions turn model output into the final chart.

- **Choosing lanes again.** After a window is filled, we keep *when* the notes come and sample *which lanes* they use again, row by row. This fixes blurred lane patterns (Section 5.1).
- **Selection.** Each window is drawn four times in one batch, at 2% more time. The discriminator of Section 3 keeps the draw it finds most human-like.
- **Passes.** After the whole song is drawn, 14 small edits run. Most of them hide a bar and ask the model again, for example to decide whether the bar should be empty, or to let a chorus that returns reuse its earlier notes.

## 3 Evaluation

A song has many valid charts, so overlap with one reference chart (F1) says little. We first tried to match statistics such as note density, pattern rates and repetition to their human values. They reached 0.7 to 1.0 times the human level, and a player still picked out our chart in 33 of 33 blind pairs. So we changed the question to the one that matters: can the chart be told from the human one?

| Tool | What it is | Role |
|:-----------|:------------------------------------------------------|:--------------------------|
| Blind play | A player plays one chart per song, human or generated, and says which it is | The final word. 50% accuracy means the player cannot tell |
| Discriminator | A classifier that sees 8 bars of chart and audio and says human or generated. Trained and tested on different songs (5 folds) | Used between playtests. AUC 0.5 means it cannot tell |
| Diagnostics | A table of specific complaints from play, each as a statistic | Warnings only |

The discriminator is the generator's own Transformer with one linear layer on top. Before trusting it, we checked it.

- **Controls.** A second human chart of the same song scores 0.48 to 0.53, so it reads as human. A human chart with its timing shifted scores 0.89 to 0.95.
- **What it sees.** We damaged human charts in specific ways. It notices shifted timing, notes where nothing sounds, chords on weak beats and floods of short long notes (0.57 to 0.82). It hardly notices changes to lane patterns such as trills (0.50 to 0.65). So we do not use it to judge lane patterns.
- **Its score depends on its training.** The same charts score 0.731 when the discriminator learned from 60 songs and 0.863 with 281. We compare only at equal sizes.
- **It favours its own backbone.** A discriminator finds charts from the model it was built on harder to tell apart. We report discriminators built on both models.
- **The chooser never scores.** The discriminator that selects draws is trained separately from the one that scores the result.

**Data.** 18,452 ranked osu!mania 4K charts, split by song into 4,766 / 249 / 286 songs for training, validation and test. Everything was developed on the validation songs. The test songs were used only for frozen systems. They were read twice, for an earlier system on 23 November and for the final one, and nothing was chosen on them in between.

## 4 Results

**The final system is still told apart.** Table 1 gives the discriminator AUC on the 281 test songs. "full-v4" is the earlier model without stems, and "ps-v1" is the final model. The "taps" view shows long notes as taps.

*Table 1. Discriminator AUC on the test songs (lower is closer to human; 0.5 is chance).*

| Discriminator built on | View | Earlier system | Final system |
|:---------|:------|:----------|:----------------------|
| full-v4 | full | 0.863 | 0.866 [0.845, 0.884] |
| full-v4 | taps | 0.776 | 0.786 [0.759, 0.812] |
| ps-v1 | full | 0.911 | 0.891 [0.874, 0.908] |
| ps-v1 | taps | 0.860 | 0.827 [0.806, 0.848] |

By the full-v4 discriminators the two systems are equal. By the ps-v1 discriminators the final system is closer to human (differences of −0.020 and −0.034, both 95% intervals below zero). Every number is far from 0.5.

**Selection is the step that helps.** Table 2 follows the earlier system step by step.

*Table 2. Discriminator AUC after each step (test songs, full-v4 discriminators).*

| Step | Full view | Taps view |
|:----------------------|:------|:------|
| Model output only | 0.922 | 0.876 |
| + keep 1 of 4 draws | 0.855 | 0.777 |
| + passes | 0.863 | 0.776 |

Selection lowers the AUC by 0.067 (95% interval 0.046 to 0.089). The passes do what they are built for: the share of songs whose returning sections repeat as in human charts rises from 41% to 82%. But the discriminator sees no difference (+0.008, interval −0.009 to +0.024).

**What is still wrong.** Against human charts on the test songs, the final system has more fast jacks (0.467 against 0.245) and more notes on positions that no other chart of the song uses (13.8% of note rows against 5.1%). In 9.6% of songs it leaves 8 or more beats empty where the human chart keeps playing. In 3.2% of charts one lane gets over 1.5 times the notes of another (human: 0.7%).

**Blind play.** In October one player compared pairs and never took our chart for the human one (0 of 33). The final model was chosen over the earlier one by blind play on 6 validation songs.

The main study is pending. It uses 16 test songs. 30 players are being recruited. Each gets 8 songs and one chart per song, human or generated, without being told which. Answers run from 0 (surely generated) to 10 (surely human). Before the study, one song was replaced by a rule: a song is left out if either of its charts has a lane imbalance over 1.5. We set this rule after seeing one outlying chart, so the study measures charts without that fault.

## 5 What we learned

### 5.1 The model knows more than plain sampling gets out of it

The first model's lane patterns were close to random. But when we hid only the lanes of one row and showed it the rest of the chart, it chose the human lanes 78% of the time (chance: 22%). The problem was the sampling, which commits to lanes early, when little of the chart is fixed. Choosing the lanes again fixed this without retraining: repeated lane patterns went from 0.9% of notes to 4.7% (human: 4.2%).

Empty bars are the same story. The model recognises a bar that a human left empty (AUC 0.99), but sampling cell by cell rarely leaves all 192 cells of a bar empty at once. A pass that asks about the whole bar does.

### 5.2 Style is the charter's choice, not the song's

How many long notes, jacks and trills a chart has depends on who wrote it. Two human charts of the same song by different charters agree on the long-note share only weakly (correlation 0.25). A model that hears only the audio writes every song in the same average style (0.12 against the human chart). Given the style numbers as inputs, it follows them (0.77).

For a new song these numbers cannot be read from the audio (correlations of 0.26 to 0.54), so the user chooses them or they are taken from a training chart.

### 5.3 Matching averages does not make a chart human-like

Three times we pushed a statistic to its human average, and each time the discriminator found the charts more easily: with less random lane choices (+0.13), with notes on unusual positions removed using other charts as an answer key (+0.03 to +0.04), and with the share of chords forced to the human value (+0.09). The averages matched, but the natural variation was gone or the change broke something else.

### 5.4 The remaining gap is rhythm

When we keep a human chart's timing and let the model choose only the lanes, a discriminator trained on exactly this comparison is almost at chance (0.559; measured with the earlier model on 120 validation songs). The same discriminator easily finds charts with 80% of their lanes shuffled (0.974), so it can see lanes. The model's lane choices are therefore close to human. What gives our charts away is *when* notes are placed.

### 5.5 Good statistics and good charts are different things

The final model looked worse on six rows of the diagnostics table and was dropped at first. In blind play it was clearly preferred: its long notes fit the music and its quiet parts were steadier. We now let play decide and use the table as a warning.

## 6 Limitations

- The charts are still told apart, by every discriminator and, in October, by a player.
- There is no autoregressive baseline. The benefits we name for diffusion (no rounding, enforced format, regenerating any part) come from its structure. We have no evidence that its charts are better.
- Human studies so far are small: one or two players, six songs each. The 30-player study is not finished.
- The 14 passes were tuned on the same validation songs as the statistics they improve, and the discriminator does not credit them.
- Only four keys, and the tempo is taken as given. For a new song the tempo is estimated, which fails when it changes mid-song.
- In our tests the style numbers and the difficulty are those of the human chart we compare against. A new song has no such chart.
- The test songs were read twice, and the playtest's exclusion rule was set after an outlying chart was seen.

## 7 Conclusion

Masked discrete diffusion gives a small generator of valid, playable 4K charts that trains on a laptop. It does not yet give charts that pass for human ones.

The most useful result is the way of evaluating. Asking whether a chart can be told apart, and not how close its statistics are, changed what we built. A discriminator makes that question cheap to ask, as long as its blind spots, its dependence on training size and its bias toward its own backbone are measured first. With those known, it pointed to the remaining gap: rhythm, not lane patterns.

Next we would bring the rhythm closer to human charts, possibly by using the discriminator to guide sampling and not only to choose among draws; run the autoregressive baseline on the same data; and give the model a view longer than 8 bars.

## References

1. C. Donahue, Z. C. Lipton, J. McAuley. Dance Dance Convolution. ICML 2017.
2. J. Yi, S. Lee, K. Lee. Beat-Aligned Spectrogram-to-Sequence Generation of Rhythm-Game Charts. ISMIR 2023 Late-Breaking Demo. arXiv:2311.13687.
3. MuG Diffusion; osu-dreamer. Community projects that generate charts with continuous diffusion.
4. J. Austin, D. D. Johnson, J. Ho, D. Tarlow, R. van den Berg. Structured Denoising Diffusion Models in Discrete State-Spaces. NeurIPS 2021.
5. H. Chang, H. Zhang, L. Jiang, C. Liu, W. T. Freeman. MaskGIT: Masked Generative Image Transformer. CVPR 2022.
6. S. S. Sahoo et al. Simple and Effective Masked Diffusion Language Models. NeurIPS 2024.
7. J. Ou et al. Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data. ICLR 2025.
8. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
9. S. Rouard, F. Massa, A. Défossez. Hybrid Transformers for Music Source Separation. ICASSP 2023.
10. D. Lopez-Paz, M. Oquab. Revisiting Classifier Two-Sample Tests. ICLR 2017.

## Appendix: settings of the final system

| Item | Value |
|:------------|:------------------------------------------------------|
| Window | 8 bars: 384 rows of 1/12 beat by 4 lanes |
| Model | 6 Transformer blocks, width 256, 4 heads, 6,948,564 parameters |
| Audio input | 144 channels (log-Mel 80, four stems of 16 bands), 4 frames per row |
| Conditions | SR, tempo, six style numbers |
| Training | 60,000 steps, AdamW, learning rate 3e-4; about 3 hours on a MacBook |
| Generation | 128 steps, random order, cosine schedule, long-note format enforced |
| Song | Windows in sequence; 2 bars kept, 6 filled |
| Selection | 4 draws per window, chosen by a discriminator |
| Passes | 14, listed in `docs/DECISIONS.md` and `scripts/system.sh` |

Code and the dated experiment log: <https://github.com/qxxiit/rhythm-chart-diffusion>. The log (`docs/EXPERIMENTS.md`) has every experiment with its prediction written before the result.
