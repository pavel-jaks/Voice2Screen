---
document_type: Technical & AI Research Report
project_name: Voice2Screen
related_spec: brs.md (v1.0.0)
version: 1.0.0
date: 2026-11-30
status: Approved Research Baseline
decision_summary:
  recommended_paradigm: Hybrid Neuro-Symbolic (Multi-Condition Streaming Phoneme-CTC Encoder + Bayesian WFST/Trie Prefix Matcher)
  rejected_v1_paradigms:
    - Pure End-to-End Cross-Modal Neural Trigger (data-starved, opaque, poor instant operator override)
    - Generic Streaming Full-STT / Whisper (violates <500ms latency, hallucinates on music/prayer)
    - Pure Classical DSP / Formant DTW (collapses under polyphonic band accompaniment)
  ambiguity_resolution_policy: Optimistic First-Syllable Trigger (<300ms) + Fast Retrospective Self-Correction (<500ms)
  input_mix_policy: Multi-Condition Native (handles full band mix, vocal stem, and a cappella without mandatory live source separation)
  recommended_ml_stack: Python 3.11+ (PyTorch, NeMo/k2, MMS/Wav2Vec2 Teacher, INT8 ONNX Export)
  recommended_live_stack: Rust (cpal + ort + cosmic-text/tiny-skia + grafton-ndi) or C#/.NET 8+ (NAudio/SDL + OnnxRuntime + SkiaSharp + NDI)
target_metrics:
  mode_a_perceived_latency_ms: <= 0
  mode_b_trigger_latency_ms: <= 350
  out_of_setlist_fallback_ms: <= 2500
  false_trigger_during_prayer_per_hour: <= 0.5
  cpu_budget_mid_laptop_percent: <= 15
---

# AI & Data Science Research: Real-Time Audio-to-Screen Triggering (`Voice2Screen`)

## 1. Executive Summary & Architectural Verdict

**The Core Problem**: Given a live, 100% offline audio stream of congregational worship (ranging from a cappella or clean vocal stems to a full polyphonic band mix with drums, guitars, keys, and reverb) and a local database of 200–2,000 plain-text songs (initially Czech `cs`, expanding to `en` and `es`), **Voice2Screen** must trigger transparent NDI lyric slides with **`< 0 ms` perceived lag** in Strictly Prepared Mode and **`< 300–500 ms` latency** from the very first sung syllable in Audio-Based Mode—while suppressing false triggers during spoken prayer over music pads or spontaneous vocal improvisation.

### The Core Question: Brand-New End-to-End Model vs. Domain-Informed Hybrid?

> **Verdict: Build "Neural Ears + Symbolic Bayesian Brain" (Option 4 — Hybrid Neuro-Symbolic Architecture), trained via Knowledge Distillation & Multimodal Synthetic Data.**

1. **Why NOT a Brand-New End-to-End Model in v1?** Training a monolithic neural network to map `(raw audio stream, candidate slide texts) -> active_slide_id` requires thousands of hours of polyphonic Czech worship recordings with exact millisecond slide boundaries to generalize across songs, singers, keys, and soundboards. Worse, end-to-end neural pointers are opaque when debugging false triggers, struggle to incorporate dynamic per-service Markov transition history (`FR-REC-05`), and cannot cleanly execute deterministic zero-latency negative overrides (*"Wrong output, try something else"*, `FR-UI-03`).
2. **Why NOT Pure Classical DSP?** Traditional formant ($F_1, F_2$) vowel trackers or MFCC Dynamic Time Warping require zero ML training, but fail catastrophically when handling full broadcast mixes (`FR-AUD-01`): acoustic guitar harmonics, piano chords, snare transients, and high-pitch female/choir vocals corrupt linear predictive coding (LPC) and pitch-dependent spectral envelopes.
3. **Why the Domain-Informed Hybrid Wins**: By decoupling **acoustic perception** (a compact `10M–25M` parameter streaming **Cache-Aware Conformer/Zipformer-CTC** model distilled to emit singing-invariant IPA phoneme posteriors every `40 ms` across both clean vocals and full band mixes) from **structural decision-making** (an exact, zero-training **Bayesian Phonetic Prefix Trie + Markov Transition Engine**), we get the best of both worlds:
   - Deep neural resilience against band accompaniment, reverb, vibrato, and pitch shifts.
   - Exact mathematical control over priors (`default_order` + `transition_history`), optimistic triggering (`< 300 ms`) with silent self-correction (`~500 ms`), `< 0.5 ms` search across 2,000 songs, mathematical Out-of-Vocabulary (prayer/improvisation) rejection, and `< 12%` CPU usage on a mid-end laptop via `INT8 ONNX`.

---

## 2. First-Principles Analysis: Acoustics, Singing & Information Theory

For both human engineers and implementation agents, understanding *why* generic Speech-to-Text (STT) fails and *why* first-syllable triggering is mathematically tractable is essential.

### 2.1. Information-Theoretic Framing (Entropy Collapse)
Generic open-vocabulary ASR searches an unconstrained sequence space $V^L$ ($\approx 50,000^8$ sentences, $\sim 40\text{–}80\text{ bits}$ of entropy). It *must* wait `1.5–3.0 s` to accumulate enough acoustic-linguistic context to resolve homophones and word boundaries.

In **Voice2Screen**, domain constraints collapse the decision entropy by an order of magnitude:

| Decision Context | Candidate Space Size ($K$) | Prior Entropy $H(P)$ | Acoustic Evidence Needed | Target Latency |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A (`STRICTLY_PREPARED`)** | $K = 1$ (next slide known; only *when* is unknown) | $\approx 0\text{ bits}$ (temporal alignment only) | End-of-current-slide phoneme cursor + onset check | **`< 0 ms`** (predictive look-ahead) |
| **Mode B (`AUDIO_BASED` In-Song)** | $K \in [3, 8]$ parts in active song | **$1.0\text{–}2.5\text{ bits}$** (after Markov transition prior) | First consonant class + initial vowel ($120\text{–}240\text{ ms}$) | **`< 300–500 ms`** |
| **Tier 1: Setlist Song Start** | $K \in [10, 24]$ (`5–12` songs $\times$ `V1`/`C` starts) | **$3.3\text{–}4.5\text{ bits}$** | First 1–2 syllables ($200\text{–}450\text{ ms}$) | **`< 500 ms`** |
| **Tier 2: Full-DB Fallback** | $K \in [400, 6,000]$ (`200–2,000` songs $\times$ entry parts) | **$8.6\text{–}12.5\text{ bits}$** | First 4–8 syllables ($1,200\text{–}2,500\text{ ms}$) | **`< 3,000 ms`** |

Because in-song transitions require resolving only **`1.0–2.5 bits`** of uncertainty, we do not need full words—detecting that a singer opened with `/h a/` (*"Haleluja"*) rather than `/p a/` (*"Pane"*) or `/s v/` (*"Svatý"*) already provides `3–5 bits` of mutual information within the first `160 ms`.

### 2.2. Acoustic Pathologies of Congregational Worship
Any viable model must survive five domain-specific phenomena that break off-the-shelf speech models:

1. **Extreme Vowel Elongation ($5\times\text{–}20\times$)**: A spoken Czech vowel lasts `60–140 ms`; a sung worship vowel frequently spans `800–3,000 ms` across melismas (pitch changes on a single vowel). Models with rigid speech duration priors hallucinate repeated syllables; **CTC (Connectionist Temporal Classification)** naturally absorbs arbitrary vowel stretching via repeated token emissions (`a a a _ a a -> a`).
2. **Neutralization of Czech Phonemic Vowel Length**: In spoken Czech, vowel duration is phonemic (`dal` vs. `dál`, `pas` vs. `pás`). **In singing, musical note duration overrides lexical vowel length.** Our phonetic representation MUST collapse Czech short/long pairs (`a/á -> a`, `e/é -> e`, `i/í/y/ý -> i`, `o/ó -> o`, `u/ú/ů -> u`), preserving only diphthong trajectories (`ou`, `au`, `eu`) and palatalized `ě`.
3. **High-Pitch Formant Aliasing & Choir Polyphony**: At high fundamental frequencies ($F_0 > 400\text{ Hz}$ in sopranos), harmonic spacing exceeds the bandwidth of the first formant $F_1$, degrading classical spectral envelope estimators. Furthermore, worship teams often sing in 2- or 3-part harmony (thirds/fifths) with room reverb.
4. **Instrumental Bleed & Percussion Transients**: Hi-hats, snare hits, and acoustic guitar pick noise produce high-frequency broadband bursts (`4–8 kHz`) acoustically similar to sibilants/fricatives (`/s/`, `/ʃ/`, `/t/`, `/f/`), while sustained synth/organ pads mimic steady-state vowels during spoken prayers.
5. **Shared Linguistic Prefixes in Worship Texts**: Worship songs frequently start multiple verses with anaphora (e.g., `Verse 1`: *"Pane můj, ty víš..."* vs. `Verse 2`: *"Pane náš, ty jsi..."*). No acoustic model can distinguish `Verse 1` from `Verse 2` during the first `450 ms` (`/p a n e/`) because the ground-truth audio is identical. Only **Optimistic Prior Triggering + Fast Retrospective Self-Correction** solves this cleanly.

### 2.3. Czech (`cs`), Spanish (`es`), and English (`en`) Phonetic Properties
Starting with **Czech (`cs`)** is a major strategic advantage:
- **Czech (`cs`)**: Near-100% deterministic grapheme-to-phoneme (G2P) mapping (~30 rule-based lines handling regressive voicing assimilation like *prosba* $\to$ `/prozba/`, final devoicing like *Bůh* $\to$ `/buːx/` $\to$ `/bux/`, palatalization `dě/tě/ně/mě`, and `ch` $\to$ `/x/`). Zero dictionary lookup failures on rare biblical names (*Golgota*, *Getsemane*, *Emanuel*).
- **Spanish (`es`)**: Equally deterministic rule-based G2P.
- **English (`en`)**: Opaque orthography (*worship*, *psalm*, *hallelujah*, *reign*), cleanly handled offline via a static dictionary (`CMUdict` / `ipa-dict`) + small neural/WFST G2P fallback (`Phonetisaurus` or `espeak-ng` library) compiled at song-import time (`WF-01`), **never in the live audio path**.

---

## 3. Architectural Options Trade-Off Study

We evaluate four distinct paradigms across latency, accuracy across all mix types, data requirements, interpretability, and implementation feasibility.

### Option 1: Brand-New End-to-End Cross-Modal Neural Trigger
- **Concept**: Train a custom streaming multimodal neural network $f_\theta(X_{t-W:t}, \{E(S_1), \dots, E(S_K)\})$ from scratch (or initialized from pretrained encoders). A causal audio encoder processes mel-spectrogram chunks while a text/phoneme encoder embeds active candidate slides; a cross-attention pointer head directly outputs categorical probabilities $(p_1, \dots, p_K, p_{\text{blank}})$ and a progress scalar $\hat{\alpha}_t \in [0, 1]$ every `40 ms`.
- **Strengths**:
  - Zero hand-crafted phonetic alignment rules; theoretically learns subtle musical phrasing and breath cues directly.
  - Single unified forward pass for active candidates.
- **Fatal Weaknesses for v1**:
  - **Severe Data Starvation**: Learning cross-modal alignment + singing invariance + band source separation + Czech phonetics simultaneously requires `500–2,000+ hours` of aligned polyphonic singing data. With limited church recordings, it severely overfits specific worship leaders and song arrangements.
  - **Poor Scaling to Full-DB Fallback (`FR-REC-02`)**: Cross-attending over `4,000` candidate parts across `1,500` songs every `40 ms` breaks CPU budgets unless rewritten as a dual-encoder retrieval model (which sacrifices fine-grained frame-level prefix alignment).
  - **Opaque Failure Modes & Brittle Controls**: Hard to inject updated `transition_history` priors (`FR-REC-05`), hard to guarantee exact optimistic-then-swap prefix semantics, and hard to debug why a piano chord triggered `Bridge`.
- **Feasibility Verdict**: **High Risk / Low Feasibility for v1.** Reserve learned cross-attention rescoring strictly for potential v3 research.

### Option 2: Conservative Classical DSP (Formant Tracking + MFCC/Chroma DTW)
- **Concept**: Energy/harmonicity Voice Activity Detection (VAD) + pitch/LPC formant extraction ($F_1, F_2, F_3$) classifying frames into 5 Czech cardinal vowels (`/a, e, i, o, u/`) + zero-crossing rate for sibilants, matched via Online Dynamic Time Warping (OLTW) against synthetic vowel templates.
- **Strengths**:
  - Tiny footprint (`< 2%` CPU, `< 10 MB` RAM), zero neural training, 100% deterministic.
- **Fatal Weaknesses for v1**:
  - **Fails Multi-Mix Requirement**: While tolerable on solo dry microphone vocals, LPC/formant and MFCC templates collapse when mixed with strummed guitars, distortion, cymbals, piano chords in the `300–3,000 Hz` vocal band, or reverberant multi-singer harmonies.
  - **Spoken Prayer False Triggers**: Cannot reliably distinguish spoken prayer over ambient synth pads from sung lyrics.
- **Feasibility Verdict**: **Unviable** given the requirement to reliably handle full broadcast mixes, vocal stems, and room mics alike in v1.

### Option 3: Off-the-Shelf Streaming Multilingual STT (e.g., Chunked Whisper / Transducer ASR) + Fuzzy Match
- **Concept**: Run `faster-whisper` (`small`/`base`), `Whisper-Streaming` (LocalAgreement-2), or a standard spoken Czech ASR model on `0.5–1.5 s` rolling audio buffers, then run Levenshtein / RapidFuzz matching against candidate slides.
- **Strengths**:
  - Can be hacked together as a proof-of-concept in 2 days.
- **Fatal Weaknesses for v1**:
  - **Violates Latency Spec (`NFR-04`)**: Whisper's 30-second encoder architecture and autoregressive decoder need multiple words (`1.2–3.0 s`) to stabilize hypotheses; single-syllable decoding produces garbage.
  - **Notorious Music/Silence Hallucinations**: On instrumental worship intros or quiet pads, Whisper routinely hallucinates stock phrases (*"Děkujeme za pozornost"*, *"Titulky vytvořil..."*) and drops elongated sung vowels completely.
  - **Hardware Cost**: Continuous chunked Whisper inference on CPU/iGPU throttles mid-end laptops running alongside OBS Studio.
- **Feasibility Verdict**: **Architectural Dead-End** for live triggering (useful only in offline batch tools).

### Option 4 (RECOMMENDED): Domain-Informed Hybrid Neuro-Symbolic Architecture
- **Concept ("Neural Ears + Symbolic Bayesian Brain")**:
  1. **Neural Front-End**: A compact (`10M–25M` param), **cache-aware streaming Conformer-CTC or Zipformer-CTC** exported to `INT8 ONNX`, fine-tuned via multi-condition distillation (clean vocal stems + full band mixes + reverb + elongated sung vowels) to output **frame-synchronous singing-normalized IPA phoneme log-posteriors** $\mathbf{z}_t \in \mathbb{R}^{|\Sigma|}$ (`|\Sigma| ≈ 38` shared universal phonemes + `<blank>` + `<music_noise>`) plus a dedicated **Singing vs. Speech vs. Instrumental frame head** $\mathbf{v}_t \in \Delta^2$ every `40 ms`.
  2. **Symbolic Domain Engine**: Deterministic, zero-training **CTC Prefix Trie / Weighted Finite-State Transducer (WFST)** + **Bayesian Markov State Machine** operating over pre-computed song `phonetic_index` structures.
- **Why It Wins**:
  - **Latency**: `40 ms` frame hop + `80–120 ms` look-ahead $\implies$ **`185–320 ms` end-to-end trigger**.
  - **Interpretability & Exact Control**: Priors, optimistic swaps, prayer suppression, and `"Try Something Else"` overrides are clean, closed-form probability updates (`< 1 ms`).
  - **Data Efficiency**: The neural model *never* needs to learn song structures or memorize specific hymns—it only learns local `150 ms` acoustic-to-phoneme mappings under music accompaniment, which transfers across *all* songs and languages (`cs`, `en`, `es`)!

### Summary Decision Matrix

| Criterion | Option 1: Brand-New E2E Neural | Option 2: Classical DSP + DTW | Option 3: Streaming Whisper + Fuzzy | **Option 4: Hybrid CTC + Bayesian WFST (Recommended)** |
| :--- | :---: | :---: | :---: | :---: |
| **Mode B Latency (`< 300–500 ms`)** | Pass (`~250 ms`) | Pass (`~180 ms`) | **Fail** (`1,500–3,500 ms`) | **Pass (`185–320 ms`)** |
| **Mode A Look-Ahead (`< 0 ms`)** | Moderate (noisy $\hat{\alpha}_t$) | Poor in band mix | **Fail** | **Excellent (monotonic phoneme cursor)** |
| **Full Band + Clean Stem Robustness** | Needs huge dataset | **Fail** on band mix | Poor on singing/band | **Excellent (multi-condition CTC)** |
| **2,000-Song Fallback (`< 3,000 ms`)** | Expensive (`O(N)` attn) | Noisy | Moderate (`2–5 s`) | **Excellent (`< 0.5 ms/frame` Trie)** |
| **Prayer / Improvisation Suppression** | Black-box threshold | Poor | Hallucinates | **Principled (LLR vs. Free-Phoneme Loop)** |
| **Instant `"Try Something Else"` (`WF-06`)** | Awkward mask hack | Easy | Slow re-decode | **Exact (`< 1 ms` prior zeroing & re-rank)** |
| **Data Needed to Train/Adapt** | `500–2,000+ hrs` | `0 hrs` | `0 hrs` | **`15–50 hrs` real + synthetic distillation** |
| **Mid-End Laptop CPU Load** | Medium (`15–35%`) | Very Low (`< 3%`) | High (`40–95%`) | **Low (`8–14%` CPU via INT8 ONNX)** |

---

## 4. Deep Dive: Recommended Hybrid Engine Design

```
+-----------------------------------------------------------------------------------+
| LIVE AUDIO INPUT (16 kHz Mono Downmix, 20 ms Ring Buffer)                         |
| Handles: Full Band Mix | Dedicated Vocal Bus | A Cappella / Room Mic              |
+-----------------------------------------+-----------------------------------------+
                                          | (40 ms hop, 80 ms causal right-context)
                                          v
+-----------------------------------------------------------------------------------+
| STAGE 1: STREAMING MULTI-CONDITION NEURAL ENCODER (INT8 ONNX, ~15-25M params)     |
| Cache-Aware FastConformer / Zipformer Backbone (Trained via Teacher Distillation) |
|                                                                                   |
|   Head A: Singing-Normalized IPA CTC Log-Posteriors  z_t in R^40  (every 40 ms)   |
|   Head B: Acoustic Activity Classifier  v_t = [P(sing), P(speech), P(inst/sil)]   |
+-------------------+---------------------------------------------+-----------------+
                    |                                             |
                    v                                             v
+---------------------------------------+   +---------------------------------------+
| STAGE 2A: ACTIVE SONG & SETLIST       |   | STAGE 2B: BACKGROUND DB TRIE          |
| BAYESIAN PREFIX ENGINE                |   | (200-2,000 Songs, ~5,000 Entry Nodes) |
| - Mode A: Full-slide CTC forced       |   | - Shared Radix Phoneme Prefix Tree    |
|   alignment + predictive look-ahead   |   | - Vectorized CTC prefix beam search   |
| - Mode B: Optimistic 1st-syllable     |   | - Promotes song to Active Session if  |
|   trigger + 1.5s retrospective swap   |   |   Active Setlist LLR stays negative   |
+-------------------+-------------------+   +---------------------+-----------------+
                    |                                             |
                    +----------------------+----------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
| STAGE 3: DECISION ARBITER, LLR GARBAGE GATE & FEEDBACK CONTROLLER                 |
| - Log-Likelihood Ratio (LLR) vs. Unconstrained Phoneme Loop (blocks prayer/improv)|
| - Configurable Hold/Blank Timer + Instant "Try Something Else" Masking (FR-UI-03) |
+------------------------------------------+----------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
| STAGE 4: RGBA TEXT RASTERIZER & NDI SENDER (BGRA/RGBA Alpha, < 10 ms render)      |
+-----------------------------------------------------------------------------------+
```

### 4.1. Why Multi-Condition Encoder Beats Mandatory Live Vocal Separation
A common instinct is to place a vocal source-separation model (e.g., `HT-Demucs` or `Mel-Band RoFormer`) in front of the recognizer. **Our latency and feasibility research advises against mandatory heavy separation in the live loop**:
- Top-tier separators (`Mel-Band RoFormer`, `BS-RoFormer`, non-causal `Demucs`) rely on large STFT windows and non-causal attention, adding **`200–500+ ms` of algorithmic latency** and saturating laptop CPUs.
- Even specialized streaming causal separators like **`HS-TasNet`** (`~23–50 ms` latency) introduce phase/musical-noise artifacts that *degrade* recognition when the input happens to be a clean vocal bus or a cappella recording (violating our v1 requirement to handle all mixes seamlessly).
- **The Superior Solution**: Train the streaming Conformer/Zipformer encoder directly with **Multi-Condition Acoustic Augmentation** (30% clean/a cappella vocals, 40% moderate band mix `+3 to +12 dB SNR`, 30% heavy band mix `-6 to +3 dB SNR` + church reverb). The encoder learns to attend to harmonic vocal formants and ignore drums/guitars natively with **`0 ms` extra latency**. Reserve causal `HS-TasNet` strictly as an optional user-toggleable "Extreme Drum/Rock Mix Pre-Filter" in settings.

### 4.2. Singing-Normalized Phonetic Index (`phonetic_index`)
During offline song import/edit (`WF-01`), each slide $s$ in language $\ell \in \{\text{cs}, \text{en}, \text{es}\}$ is compiled into a compact sequence of **Singing-Normalized IPA Tokens** $\mathbf{y}(s) = (y_1, \dots, y_M)$:
1. **Vowel Length Collapse (`cs`)**: `á -> a`, `é -> e`, `í/ý/y -> i`, `ó -> o`, `ú/ů -> u`.
2. **Coarticulation & Assimilation (`cs`)**: Apply standard Czech regressive voicing assimilation *across word boundaries* too (e.g., *"Náš Bůh"* $\to$ `/n a ʃ b u x/` $\to$ `/n a ʒ b u x/` with optional arc `/ʃ | ʒ/` in a miniature 2-path lattice so either sung pronunciation scores 1.0!).
3. **Broad Phonetic Class Backoff**: Alongside exact phonemes, store broad manner/place classes (`VOWEL_OPEN`, `VOWEL_FRONT`, `VOWEL_BACK`, `SIBILANT`, `NASAL`, `PLOSIVE`) for ultra-early (`80–120 ms`) onset scoring when consonants are partially masked by a snare or guitar strum.

### 4.3. Mathematical Engine for Mode B: Optimistic Trigger + Fast Self-Correction
Let the current structural part be $P_i$, and let $\mathcal{C}$ be the candidate next parts (in-song parts + optional next setlist song start).

#### 1. Dirichlet-Smoothed Historical Prior (`FR-REC-05`)
To cold-start cleanly from `default_order` and smoothly adapt to `transition_history` without manual weight editing:
$$P_{\text{prior}}(P_j \mid P_i) = \frac{\kappa \cdot \mathbb{I}[P_j = \text{next}_{\text{default}}(P_i)] + \epsilon + N_{i \to j}}{\kappa + |\mathcal{C}|\epsilon + \sum_{k \in \mathcal{C}} N_{i \to k}}$$
where $N_{i \to j}$ is the decayed historical transition count (e.g., exponential decay $\gamma = 0.95$ per service so recent band habits dominate), $\kappa \approx 5.0$ anchors `default_order` for new songs, and $\epsilon \approx 0.25$ ensures every part (e.g., an unexpected repeat of `Chorus` or spontaneous jump to `Bridge`) retains non-zero prior probability.

#### 2. Streaming CTC Prefix Log-Likelihood & Out-of-Vocabulary Gate (`FR-REC-06`)
When Head B detects singing onset ($P_{\text{sing}}(t) > \tau_{\text{sing}}$, marking anchor frame $t_0$), we evaluate the streaming CTC forward prefix probability $P_{\text{CTC}}(O_{t_0:t} \mid \text{prefix}(\mathbf{y}(P_j)))$ using standard $O(1)$-per-frame dynamic programming over the first $L_{\text{prefix}} = 16$ phonemes of each candidate $P_j$.

To prevent spoken prayers, sermons, or improvised lyrics (*"Ó Pane, chválíme tě..."* when not in the slide) from forcing a match into the least-bad candidate, we maintain an unconstrained **Free-Phoneme Background Score** (acoustic garbage model):
$$\mathcal{L}_{\text{free}}(t_0:t) = \sum_{\tau = t_0}^{t} \max_{c \in \Sigma} \log P(\text{token}_\tau = c \mid O_\tau)$$
Each candidate $P_j$ is scored by its **Normalized Log-Likelihood Ratio (LLR)** combined with the structural prior:
$$S_t(P_j) = \underbrace{\log P_{\text{CTC}}\!\left(O_{t_0:t} \mid \text{prefix}(\mathbf{y}(P_j))\right) - \mathcal{L}_{\text{free}}(t_0:t)}_{\text{Acoustic Prefix Match vs. Free Singing/Speech}} + \beta \log P_{\text{prior}}(P_j \mid P_i)$$

#### 3. Two-Phase Optimistic Trigger & Silent Swap Policy
This directly resolves shared-prefix ambiguity (e.g., `V1`: *"Pane můj..."* vs. `V2`: *"Pane náš..."*):
- **Phase 1 — Optimistic First-Syllable Trigger (`150–320 ms`)**:
  - As soon as at least **1 vowel nucleus** (`>= 2` non-blank phoneme frames, `~80–120 ms` of voiced singing) is observed AND $\max_j S_t(P_j) > \tau_{\text{open}}$ AND posterior confidence $P(P_{j^*} \mid O_{t_0:t}, P_i) = \text{softmax}(S_t)_{j^*} > 0.65$, **immediately project slide $P_{j^*}$ to NDI**.
  - In the *"Pane můj"* (`V1`) vs. *"Pane náš"* (`V2`) case after `Chorus 1`, both share identical acoustic likelihoods on `/p a/`, so $P_{\text{prior}}(V_2 \mid C_1) \gg P_{\text{prior}}(V_1 \mid C_1)$ immediately selects **`V2` within ~250 ms**.
- **Phase 2 — Retrospective Verification Window (`320–1,500 ms`)**:
  - Keep all runners-up alive in the prefix beam for `1,500 ms` (`~12–16` phonemes).
  - If the worship leader unexpectedly sang *"Pane můj"* (`V1` repeat instead of `V2`), at `t ≈ 500–650 ms` the acoustic likelihood on `/m u j/` vs. `/n a ʃ/` diverges sharply ($\Delta \text{LLR} > 4.5\text{ nats}$), overriding the prior and **silently swapping the NDI frame to `V1`** with hysteresis (max 1 swap per phrase to prevent oscillation).
  - Conversely, if the singer is improvising off-script lyrics, $S_t(P_{j^*})$ drops below $\tau_{\text{reject}}$ across *all* candidates as syllables accumulate, and the screen clears cleanly to transparent (`WF-05`).

#### 4. Zero-Latency Operator `"Try Something Else"` (`WF-06` / `FR-UI-03`)
Because we retain the rolling `3.0 s` phoneme posterior ring buffer $\mathbf{Z}_{t-75:t}$ in RAM (`75 frames × 40 floats = 12 KB`!), when the operator presses the `"Wrong output, try something else"` hotkey:
1. Add current active hypothesis $P_{\text{bad}}$ to a temporary exclusion mask $\mathcal{M}_{\text{suppress}}$ ($P_{\text{prior}}(P_{\text{bad}}) \leftarrow 0$).
2. Re-score $\mathbf{Z}_{t-75:t}$ in **`< 1 ms`**:
   - If a runner-up candidate $P_{j'}$ satisfies $S_t(P_{j'}) > \tau_{\text{fallback}}$, **swap NDI frame immediately (`< 16 ms`)**.
   - If no candidate passes (e.g., it was actually a prayer/false trigger, or out-of-setlist), immediately trigger Tier-2 Full-DB Trie search on $\mathbf{Z}_{t-75:t}$ or blank the NDI output.
3. Log confirmed overrides to `transition_history` once the replacement slide completes.

### 4.4. Mathematical Engine for Mode A: Predictive Look-Ahead (`< 0 ms` Perceived Lag)
How do we achieve `< 0 ms` perceived lag using **plain text lyrics only** (no BPM, no MIDI, no chords)?
1. Once slide $s_k$ of length $M$ phonemes $(y_1, \dots, y_M)$ is active, run **monotonic online CTC forward alignment** across the *entire* slide sequence $\mathbf{y}(s_k)$.
2. At every `40 ms` frame $t$, compute the expected phoneme cursor position $\mu_t = \sum_{m=1}^M m \cdot \gamma_t(m)$ and smoothed phoneme velocity $v_t$ (phonemes/sec).
3. **Predictive Trigger Rule**: Advance to known next slide $s_{k+1}$ as soon as the singer enters the **final syllable nucleus** of $s_k$ ($m \ge M - 2$, i.e., `~150–300 ms` *before* they finish sustaining the final word of slide $s_k$!).
   - *Human perception insight*: Worshippers read the *next* line during the sustained final vowel / breath at the end of the *current* line. Triggering on the final vowel of slide $s_k$ yields **`-150 to -300 ms` perceived lead time** (`< 0 ms` lag!) without needing musical tempo metadata.
4. **Instrumental Interlude Guard**: What if slide $s_k$ was the end of `Verse 1`, we pre-display slide 1 of `Chorus`, and the band plays a `20 s` guitar solo or begins spontaneous prayer?
   - If $P_{\text{sing}}(t)$ stays near zero (pure instrumental solo), hold the pre-displayed `Chorus` up to a configurable `Prepared Look-Ahead Hold Timeout` (e.g., `10–15 s`) or until singing resumes.
   - If **spoken speech** ($P_{\text{speech}}(t) > 0.7$) or **unmatched singing** ($\text{LLR}_t < \tau_{\text{reject}}$) occurs for `> 1.2 s`, blank the screen until matched singing resumes!

### 4.5. Tier-2 Full-Database Fallback (`200–2,000` Songs in `< 3,000 ms`)
- At startup (and incremental DB edit), insert the `phonetic_index` prefix (first `20` phonemes, `~5–7` words) of every structural part across all `2,000` songs (`~8,000` total part entries) into a **Shared Radix Phoneme Prefix Trie**.
- Because worship songs heavily share common Czech prefixes (*"Haleluja"*, *"Pane"*, *"Svatý"*, *"Chvalte"*), `8,000` sequences compress into only `~2,500` early trie nodes!
- Evaluating vectorized CTC prefix transitions over active trie beam states (`beam_size = 64`) takes **`< 0.4 ms` per `40 ms` frame** on a single CPU thread.
- Whenever no active song is locked (or active setlist $\max S_t < \tau_{\text{setlist}}$ after `800 ms` of clear singing), the parallel Full-DB Trie accumulates acoustic evidence over `1.2–2.5 s` (`4–8` syllables). Once a unique song part exceeds $\tau_{\text{db\_lock}}$ (`LLR > +8.0 nats` and margin over #2 candidate `> +2.5 nats`), it promotes that song into the active `ProjectionSession` (`WF-04`).

---

## 5. Data Strategy: Mining Existing Recordings + Multimodal Synthetic Data

Training/adapting Stage 1 (the `15–25M` param streaming multi-condition CTC + Singing/Speech/Inst model) requires aligned `(audio, phoneme_timestamps, activity_class)` data. Because clean annotated Czech polyphonic worship datasets do not publicly exist, we combine **Automated Mining of Existing Screen-Projected Recordings** (for our Gold Evaluation Benchmark) with a **Multimodal Synthetic Singing Factory** (for scalable training).

```
+-----------------------------------------------------------------------+
| TRACK A: EXISTING WORSHIP VIDEOS -> GOLD BENCHMARK & REAL ADAPTATION  |
|                                                                       |
|  [OBS / Stream Video + Audio] + [FreeWorship XML Songbook]            |
|        |                                    |                         |
|        v (1 fps frame-diff + VLM/OCR)       | (Fuzzy match)           |
|  [Coarse Slide Intervals (+-1.5s operator lag)]                       |
|        |                                                              |
|        v (Offline Non-Causal Teacher: Mel-Band RoFormer Vocal Stem    |
|           + Bidirectional MMS/Wav2Vec2-XLSR Forced Phoneme Aligner)   |
|  [Exact Millisecond Syllable/Slide Ground-Truth Benchmark Dataset!]   |
+-----------------------------------------------------------------------+

+-----------------------------------------------------------------------+
| TRACK B: MULTIMODAL & GENERATIVE SYNTHETIC DATA FACTORY (50-200 hrs)  |
|                                                                       |
|  1. Open-Weights Generative Singing (ACE-Step Lyric2Vocal /           |
|     DiffSinger w/ Czech IPA) fed directly with FreeWorship Lyrics     |
|  2. Singing-Warped Speech/TTS (CommonVoice CS + Piper/F5-TTS ->       |
|     WORLD Vocoder Vowel Stretch 3x-12x + MIDI Pitch Contours + Choir) |
|  3. Hard Negative Generator (Spoken Czech Sermons/Prayers + Pad/Keys, |
|     Improvised Non-DB Phrases, Guitar Strums, Coughs/Applause)        |
|        |                                                              |
|        v (Dynamic Multi-Condition Acoustic Mixer)                     |
|  Mix Vocals w/ Stems (MoisesDB/MUSDB18/Worship Pads) @ [-6dB..+inf]   |
|  + Church Room Impulse Responses (RT60 = 0.6s - 2.8s)                 |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
              [Train/Distill Causal Streaming Student ONNX]
```

### 5.1. Track A: Turning Existing Screen-Projected Videos into Millisecond-Exact Ground Truth
You already possess past service recordings with projected lyrics visible on screen. **Crucial Data Science Pitfall**: Human projectionists click slides **`300–1,500 ms` late** (on spontaneous transitions) or **`200–500 ms` early** (on known transitions). Training or benchmarking directly against raw video-switch timestamps teaches the model human lag!

**Automated Two-Pass De-Lagging Pipeline**:
1. **Visual Slide Extraction**: Detect pixel changes in the lyric region (`10 fps` lightweight perceptual hash diff) and run OCR (`PaddleOCR` / `EasyOCR` or a local VLM) matched via fuzzy search against the `FreeWorship XML` library. This automatically identifies *which* songs and *which exact sequence of slides* were sung, within a coarse `±3.0 s` window.
2. **Offline "Oracle Teacher" Forced Alignment**: Since this runs offline on a dev machine/GPU without real-time constraints, pass the audio through **non-causal `Mel-Band RoFormer`** (SOTA vocal isolation) and run **bidirectional `Meta MMS-1B` / `Wav2Vec2-XLSR-53` Czech CTC Forced Alignment** (`torchaudio.functional.forced_align`) on the known slide sequence.
3. **Result**: Exact `±20 ms` ground-truth timestamps of the **first sung phoneme of every slide** across real church services—creating an uncorrupted **Gold Evaluation Benchmark** (and high-value real fine-tuning split) with almost zero manual labeling!

### 5.2. Track B: Synthesizing Training Data with Multimodal & Generative Audio Models
Because our streaming student only learns **local acoustic-to-phoneme posteriors** (`~160–300 ms` receptive field focus) and **Singing vs. Speech vs. Instrumental classification**, synthetic data is extraordinarily effective here—especially when paired with Teacher-Student Knowledge Distillation:

1. **Generative Singing Models (True Singing Articulation & Vibrato)**:
   - **`ACE-Step` (MIT-licensed open weights)** (`Lyric2Vocal` + `Singing2Accom`) and **`OpenVPI DiffSinger`** (adapted via Czech IPA phonemizer): Feed lines directly from the `FreeWorship XML` corpus across diverse musical styles (`acoustic worship`, `contemporary gospel band`, `choir hymn`, `piano ballad`) and vocal timbres.
   - Because generative end-to-end music models don't always expose exact frame-level phoneme alignments, pass generated tracks through our **Offline Oracle Teacher (`Mel-Band RoFormer` + `MMS/XLSR` forced aligner)** to produce frame-level soft phoneme teacher logits $\mathbf{z}^{\text{teacher}}_t$ for **KL-divergence distillation**!
2. **Singing-Warped Speech & TTS (Exact Alignment, Massive Speaker Diversity)**:
   - Take `Mozilla CommonVoice Czech` (`~60+ hrs`), `VoxPopuli Czech`, `ParCzech`, and multi-speaker Czech TTS (`F5-TTS` / `Piper`) reading worship lyrics.
   - Apply **DSP Singing Transformation**: Extract $F_0$, spectral envelope, and aperiodicity (`WORLD` vocoder / `PyWorld` or `torch-pitch-shift` + `rubberband`), stretch vowel nuclei `3×–12×` while keeping plosive/fricative consonant durations natural (`40–90 ms`), quantize/modulate $F_0$ onto random diatonic worship MIDI melodies (`110–650 Hz`) with `5–6 Hz` synthetic vibrato, and stack `2–5` pitch/timing-jittered voices to simulate unison/harmony congregation singing!
3. **Hard-Negative Synthesis (Critical for `FR-REC-06` Silence/Prayer Suppression)**:
   - Mix spoken Czech prayers/sermons (`ParCzech` / church sermon audio) over warm ambient worship synth pads and soft arpeggiated piano/guitar (`-3 dB` to `+10 dB`). Train Head B (`P(speech)` vs `P(sing)`) explicitly on this boundary—solving the **#1 failure mode in automated church software** (spoken pastoral prayer over worship music pads).
4. **Multi-Condition Mixing Matrix**:
   - Dynamically mix vocal tracks on-the-fly during PyTorch training across all required v1 input regimes:
     - `25%` **Clean / Dry Vocal Stem** (simulating direct console vocal bus).
     - `20%` **A Cappella + Church RIR Reverb** ($RT_{60} \in [0.6, 2.8]\text{ s}$, simulating room/congregation).
     - `30%` **Light Acoustic Mix** (acoustic guitar / piano stems at `+3 to +12 dB` vocal-to-instrument SNR).
     - `25%` **Full Band Broadcast Mix** (drums, bass, electric guitars, keys from `MoisesDB` / `MUSDB18-HQ` / `Slakh2100` at `-6 to +6 dB` SNR, plus compressor/limiter broadcast bus mastering).

---

## 6. End-to-End Latency Budget & Hardware Feasibility

Target hardware (`NFR-02`): Standard mid-end laptop (e.g., Intel Core i5 / AMD Ryzen 5 / Apple M1, 8–16 GB RAM, CPU-only inference so GPU remains 100% free for OBS Studio if running on the same machine).

### 6.1. Millisecond-by-Millisecond Latency Breakdown (Mode B In-Song Trigger)

| Pipeline Stage | Design Parameter | Latency Contribution | CPU Cost (4-core i5) |
| :--- | :--- | :---: | :---: |
| **1. OS Audio Capture** | WASAPI Shared/Low-Latency (Win), CoreAudio (macOS), PipeWire/ALSA (Linux) | `10 – 20 ms` | `< 0.5%` |
| **2. Streaming Frame Buffer** | `40 ms` hop (`640` samples @ `16 kHz`) + `80 ms` causal right-context (`2` look-ahead frames) | `80 – 120 ms` | `< 0.2%` |
| **3. INT8 ONNX Encoder Inference** | `~18M` param Cache-Aware FastConformer / Zipformer (`sherpa-onnx` / `ort`, 2 threads) | `4 – 9 ms` | `6 – 10%` |
| **4. Acoustic Evidence Accumulation** | `2–3` voiced frames (`80–120 ms` of initial syllable/vowel) + Bayesian Trie/LLR update | `80 – 120 ms` | `< 0.5%` |
| **5. RGBA Text Render + NDI Send** | CPU 2D glyph rasterization (`1920x1080` BGRA dirty-buffer) + `NDIlib_send_send_video_v2` | `6 – 14 ms` | `1 – 3%` |
| **TOTAL END-TO-END LATENCY** | **First sung phoneme onset $\to$ OBS NDI frame arrival** | **`180 – 283 ms`** | **`~8 – 14%` CPU** |

- **Mode B Target (`< 300–500 ms`)**: **Comfortably met (`~180–285 ms` p50, `~340 ms` p95)**, with `< 200 MB` total process RAM!
- **Mode A Target (`< 0 ms` perceived lag)**: Triggered on final syllable nucleus of the preceding slide (`-150 to -300 ms` ahead of target line onset).
- **Tier-2 Full-DB Fallback (`< 3,000 ms`)**: `4–8` syllables (`1,200–2,200 ms` of singing) + `~140 ms` pipeline delay = **`1,350–2,350 ms`**.

---

## 7. Technology Stack Evaluation & Concrete Recommendation

Because the training/data factory and the live church projection appliance have completely different ergonomic needs, **decouple the offline ML pipeline from the live cross-platform runtime via an `ONNX + JSON` model contract**.

### 7.1. Offline ML, Data & Benchmarking Stack: `Python 3.11+`
- **Training & Distillation**: `PyTorch 2.x` + `NVIDIA NeMo` (Cache-Aware FastConformer-CTC) or `Icefall / k2` (Streaming Zipformer-CTC, natively compatible with `sherpa-onnx`).
- **Offline Teacher & Separation**: `audio-separator` (`Mel-Band RoFormer`), `transformers` / `torchaudio` (`facebook/mms-1b-all` or `wav2vec2-large-xlsr-53` fine-tuned on Czech CommonVoice).
- **Synthetic Audio**: `ACE-Step` / `DiffSinger`, `pyworld`, `pedalboard` (Spotify's fast C++ audio VST/compressor/reverb library for Python), `pyroomacoustics` (RIR simulation), `audiomentations`.
- **Artifact Export**: Single quantized `encoder_int8.onnx` (`~20–28 MB`) + `tokens.json` + deterministic `g2p_rules.json`.

### 7.2. Live Projection Engine & Song Manager Stack Comparison

| Stack Option | Audio Capture | ONNX Inference | RGBA Text + NDI Alpha | CLI & Optional Song Editor UI | Packaging & Cross-Platform Feasibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Rust (Recommended #1)** | `cpal` (WASAPI, CoreAudio, ALSA/PipeWire) | `ort` (official ONNX Runtime wrapper) | `cosmic-text` + `tiny-skia` (`<1.5ms` 1080p RGBA) + `grafton-ndi` | Single `<15 MB` static CLI binary; `Tauri` or `egui` for Song DB Editor | **Best-in-class**: Zero GC pauses, trivial single-binary install on Win/Mac/Linux, rock-solid real-time threads. |
| **2. C# / .NET 8+ (Strong #2)** | `SoundFlow` / `SDL2` / `PortAudioSharp2` | `Microsoft.ML.OnnxRuntime` | `SkiaSharp` (`SKBitmap` `Bgra8888`) + NDI P/Invoke | Native AOT CLI binary; `Avalonia UI` for cross-platform Song Editor | **Excellent**: High developer velocity, great XML (`FreeWorship`) & SQLite tooling; requires care pinning GC buffers for NDI. |
| **3. Pure Python (Fast Prototype, Weak Distribution)** | `sounddevice` (PortAudio) | `onnxruntime` / `sherpa-onnx` | `pyvips` / `Pillow` / `PyCairo` + `cyndilib` | `Typer`/`Textual` CLI; `NiceGUI` / `PySide6` Editor | **Good for PoC, Painful for End Users**: PyInstaller bundles with ONNX + NDI + UI bloat to `300–600 MB` and suffer macOS/Win AV signing friction & GIL jitter. |

> **Recommendation**:
> 1. Build the **ML Training, Video-OCR Benchmark Extractor, and Algorithm Prototype in Python** first (validating exact latency and accuracy against recorded Czech services in days, not months).
> 2. Implement the **Production Live CLI Engine & Song Database Manager in Rust** (or **C#/.NET 8+ with Avalonia** if the developer strongly prefers C#), consuming the exported `.onnx` model. Both Rust and .NET 8 cleanly satisfy `FR-UI-02` (headless CLI-first), `NFR-01` (100% offline), `NFR-02` (lightweight CPU/RAM), and `NFR-03` (Windows/macOS/Linux).

---

## 8. Agent-Executable Contracts & Implementation Roadmap

To make this research directly actionable for downstream human developers and AI coding agents, below are the canonical module contracts and phased execution milestones.

### 8.1. Canonical ONNX Acoustic Model Contract (`acoustic_model_v1`)
- **Inputs**:
  - `features`: `float32[1, T_chunk, 80]` — 80-bin log-Mel spectrogram (`16 kHz`, `25 ms` window, `10 ms` stride; `T_chunk = 12` frames = `40 ms` new audio + `80 ms` right-context, subsampled $4\times$ inside encoder to `1` output step per `40 ms`).
  - `cache_last_channel`, `cache_last_time`: streaming encoder state tensors passed recurrently across chunks without recomputing history.
- **Outputs**:
  - `phoneme_log_probs`: `float32[1, 1, 40]` — log-softmax over shared singing-normalized IPA vocabulary (`<blank>`, `a, e, i, o, u, b, d, dʒ, f, g, h, x, j, k, l, m, n, ɲ, p, r, r̝, s, ʃ, t, ts, tʃ, v, z, ʒ`, plus EN/ES extensions `θ, ð, ŋ, w, ə, æ`). Notice Czech **`ř` (`/r̝/`)** is explicitly retained—it is acoustically unmistakable and acts as a high-entropy anchor!
  - `activity_probs`: `float32[1, 1, 3]` — `[P_singing, P_speech, P_instrumental_or_silence]`.
  - `next_cache_*`: updated streaming states.

### 8.2. Canonical Song Storage Schema Recommendation (`FR-DB-01`)
Use **SQLite (`songs.db`) as the transactional runtime store** (safe concurrent access between standalone Song Editor `FR-DB-05` and live CLI Engine `FR-UI-02` via WAL mode) paired with **1-file-per-song YAML import/export** for Git-friendly human/agent readability:
- `songs(id, title, language, default_order_json, updated_at)`
- `parts(id, song_id, label, part_type)` — enforces `FR-DB-02` structural isolation.
- `slides(id, part_id, slide_index, lyrics_text, phonetic_tokens_json, broad_classes_json)`
- `transitions(song_id, from_part_id, to_part_id, decayed_weight, raw_count, last_observed_at)` — strictly updated by engine (`FR-REC-05`).

### 8.3. Phased Execution & Risk-Retirement Roadmap

| Phase | Milestone | Key Deliverables & Validation Gate |
| :--- | :--- | :--- |
| **Phase 0: Gold Benchmark & G2P (`Week 1–2`)** | **Zero-Guesswork Evaluation Harness** | 1. Implement `FreeWorship XML` parser + deterministic Czech singing-normalized G2P.<br>2. Run Track-A Video OCR + Offline `Mel-Band RoFormer` + `MMS` forced aligner on existing recorded Czech worship videos to build a **Gold Benchmark** (`>= 20` real song performances + `>= 15 min` spoken prayer/transitions).<br>3. Define automated metrics: `ModeB_Latency_p50/p95`, `Slide_Accuracy@500ms`, `False_Triggers_Per_Prayer_Hour`. |
| **Phase 1: Off-the-Shelf Baseline PoC (`Week 3–4`)** | **Zero-Training Hybrid Prototype (Python)** | 1. Plug a stock pretrained streaming multilingual Zipformer (`sherpa-onnx`) / FastConformer into the **Bayesian CTC Prefix Matcher + Trie**.<br>2. Measure baseline latency & accuracy on the Gold Benchmark across dry vocals vs. full band mixes.<br>*Gate*: Proves symbolic Bayesian + optimistic-swap state machine before spending GPU hours on custom training. |
| **Phase 2: Synthetic Data & Student Distillation (`Week 5–7`)** | **Singing & Full-Band Hardening** | 1. Generate `50–100 hrs` of multi-condition Czech worship training data (`ACE-Step`/`DiffSinger` + singing-warped `CommonVoice` + `MoisesDB` stems + spoken prayer hard negatives).<br>2. Distill/fine-tune the `~20M` Cache-Aware Conformer/Zipformer dual-head model and export to `INT8 ONNX`.<br>*Gate*: Must hit **`< 350 ms` p90 trigger latency** and **`< 0.5` false triggers/hr** on real recorded services. |
| **Phase 3: Cross-Platform CLI + NDI Alpha (`Week 8–10`)** | **Production Live Engine (`v1.0`)** | 1. Implement live runtime in **Rust** (or **.NET 8**): low-latency audio capture, `ort` inference, Mode A + Mode B + Tier-2 DB Trie, `"Try Something Else"` hotkey/webhook, and `1920x1080` RGBA NDI output.<br>2. Build decoupled Song Database Editor & Setlist Builder (`FR-DB-05`).<br>*Gate*: Smooth `< 15%` CPU burn alongside OBS Studio on a mid-end Windows/macOS/Linux laptop. |
| **Phase 4: Multilingual Expansion (`v1.1+`)** | **English (`en`) & Spanish (`es`)** | 1. Enable Spanish deterministic G2P + English `CMUdict`/phonemizer at import time.<br>2. Mix `en`/`es` singing stems into the same universal 40-phoneme encoder training mix—zero runtime architectural changes required. |

---

## 9. Key Risks & Concrete Mitigations

1. **Risk: Worship leader prays Rhythmically / Semi-Sung over loud musical pads ("Prophetic/Spontaneous Singing" `WF-05`)**.
   - *Mitigation*: Head B (`P_sing` vs `P_speech`) handles spoken prayer, while the **Unconstrained Free-Phoneme LLR Gate** ($\log P_{\text{CTC}}(\text{slide}) - \mathcal{L}_{\text{free}}$) handles *sung* improvisation! Even if someone sings beautifully in tune, if their syllables don't match any candidate slide prefix better than unconstrained phoneme decoding over `3–4` syllables (`~800 ms`), the optimistic slide is suppressed/cleared immediately.
2. **Risk: Heavy Drum/Cymbal Transients Trigger Premature Consonant Matches before Singers Open Their Mouths**.
   - *Mitigation*: Require **both** Head B $P_{\text{sing}}(t) > \tau_{\text{sing}}$ **and** at least **one sustained harmonic vowel nucleus (`>= 2` frames = `80 ms`)** before firing an optimistic trigger; never trigger on unvoiced fricatives/plosives (`/s, t, k, p/`) alone.
3. **Risk: Mid-Slide Jumping (Worship leader skips lines 1–2 of Verse 1 and starts singing mid-verse, or repeats only the last 2 lines of Chorus)**.
   - *Mitigation*: Because `FR-DB-02` breaks structural parts into individual **slides** (`2–4` lines each), include *all slides* of active song parts in the candidate set $\mathcal{C}$ with a smaller intra-part jump prior ($\epsilon_{\text{slide}} \ll P_{\text{part\_entry}}$). If a leader repeats the second half of a chorus ("tag"), the high acoustic LLR overrides the small prior within `~350–450 ms`!
