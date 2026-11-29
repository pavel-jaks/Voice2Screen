---
document_type: Business Requirement Specification (BRS)
project_name: Voice2Screen
version: 1.0.0
date: 2026-11-29
status: Draft / Baseline
target_platforms:
  - Windows
  - macOS
  - Linux
runtime_mode: 100% Offline (Local processing on mid-end laptop hardware)
primary_languages:
  - cs (Czech - Initial Target)
  - en (English - Expansion Target)
  - es (Spanish - Expansion Target)
---

# Business Requirement Specification (BRS): Voice2Screen

## 1. Executive Summary & Vision

**Voice2Screen** is an offline, cross-platform application designed to automate the projection of worship song lyrics in church fellowship settings. By listening to a live audio stream of the congregation and worship leaders, the system identifies which song and which specific structural part (verse, chorus, bridge) and slide are currently being sung, and outputs the corresponding lyrics in real time via an **NDI video stream with an alpha channel (transparent background)** for downstream consumption by broadcast/projection software such as OBS Studio.

The core philosophy of Voice2Screen is **hands-free operation** powered by domain-informed probabilistic matching: rather than relying on slow, generic full-sentence Speech-to-Text (STT), the system predicts likely upcoming song sections using structural knowledge and historical transition weights, confirming the active slide on the very first sung syllable or vowel.

---

## 2. System Context & Architecture Overview

```
+-----------------------------------------------------------------------+
|                           AUDIO INPUT LAYER                           |
|  - Primary: Direct Video/Broadcast Stream Audio Output (Mixed/Clear)  |
|  - Future: Built-in Laptop / Room Microphone                          |
|  - Channels: Mono & Stereo (with stereo-to-mono downmix support)      |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                       VOICE2SCREEN CORE ENGINE                        |
|                                                                       |
|  +-----------------------------+   +-------------------------------+  |
|  |   Probabilistic Matcher     |   |   Operating Modes             |  |
|  | - Phonetic/Syllable Trigger |   | - Mode A: Strictly Prepared   |  |
|  | - Transition Weight Matrix  |   |   (Look-ahead display)        |  |
|  | - Unmatched/Silence Detector|   | - Mode B: Audio-Based         |  |
|  +--------------+--------------+   |   (Spontaneous part matching) |  |
|                 |                  +---------------+---------------+  |
|                 v                                  |                  |
|  +-------------------------------------------------+---------------+  |
|  |                Active Setlist & Fallback Search                 |  |
|  |  1. Match against Pre-service Setlist (Fast path)               |  |
|  |  2. Fallback search across Entire Song Database (Tolerant path) |  |
|  +---------------------------------+-------------------------------+  |
+------------------------------------|----------------------------------+
                                     |
         +---------------------------+---------------------------+
         | (Read Lyrics & Update                                 | (Real-time Video Frame
         |  Historical Weights)                                  |  Stream w/ Alpha)
         v                                                       v
+------------------------------------+  +-----------------------------------+
|      SONG DATABASE & MANAGER       |  |         NDI OUTPUT STREAM         |
|  - Custom Developer-Chosen Format  |  |  - Transparent Background (RGBA)  |
|  - Multi-format Importer (e.g.,    |  |  - Configurable Hold/Blank Timer  |
|    FreeWorship XML, OpenLP, etc.)  |  |  - Consumed by OBS / vMix / etc.  |
|  - Standalone Human-Readable UI    |  +-----------------------------------+
+------------------------------------+
```

---

## 3. Domain Model & Core Entities

For both human developers and AI coding agents, the domain consists of the following canonical entities:

### 3.1. `Song`
- **`id`**: Unique identifier (UUID or slug).
- **`title`**: Primary title of the song.
- **`language`**: Single ISO 639-1 language code per song (Rule: **1 Song = 1 Language**; primary targets: `cs`, `en`, `es`).
- **`parts`**: Collection of structural blocks (`Verse 1`, `Verse 2`, `Chorus`, `Bridge`, `Tag`, etc.).
  - Each `Part` contains user-defined line breaks / slides.
  - **Hard Constraint**: A single slide must never combine lines from different structural parts (e.g., lines from a `Verse` and a `Chorus` must never appear on the same slide).
- **`default_order`**: Sequence of part IDs representing the standard arrangement (e.g., `["V1", "C", "V2", "C", "B", "C"]`).
- **`transition_history`**: Automatically maintained directed graph / Markov matrix of historical transitions between parts and slides (updated strictly by the application based on actual sessions and manual feedback).
- **`phonetic_index`** *(Derived/Cached)*: Pre-computed phonetic/vowel/syllable prefixes for the opening words of every song, structural part, and slide to enable ultra-low-latency matching.

### 3.2. `Setlist`
- **`id`**: Unique identifier for a service session.
- **`date` / `name`**: Metadata for the worship service.
- **`items`**: Ordered list of `Song` references expected to be sung during the service, optionally with a service-specific part order override.

### 3.3. `ProjectionSession`
- Runtime state tracking the active `Setlist`, current `Song`, current `Part`, current `Slide`, operating mode (`STRICTLY_PREPARED` vs. `AUDIO_BASED`), and real-time audio confidence metrics.

---

## 4. End-to-End User Workflows

### WF-01: Song Database Management & Import (Offline / Pre-Service)
1. **Import**: The user imports existing song libraries from external church projection software—starting with **FreeWorship (XML format)**, with architectural extensibility for other common formats (OpenLP, OpenSong, ProPresenter, ChordPro, plain text).
2. **Curation & Formatting**: Using a human-readable Song Database Manager (which may be a standalone application decoupled from the live projection engine), the user edits song lyrics, assigns the song's language, defines structural parts (`Verse`, `Chorus`, etc.), and configures line/slide breaks within each structural part.
3. **Default Arrangement**: The user defines or verifies the `default_order` of structural parts for the song.

### WF-02: Pre-Service Setlist Preparation
1. Before the service begins, the user selects the planned songs from the database to form a **Setlist**.
2. For each song (or globally for the session), the user selects the desired operating mode:
   - **Strictly Prepared Mode** (follows a known structural order with predictive look-ahead).
   - **Audio-Based Mode** (follows spontaneous structural jumps dynamically from audio).

### WF-03: Hands-Free Live Projection (Setlist Match)
1. The live projection engine starts (can be headless/CLI or minimal UI) and begins listening to the configured audio input and broadcasting an NDI stream (initially blank/transparent).
2. Singers begin a song directly with the first words (songs typically have no distinct instrumental intro and may even start directly with the chorus).
3. The engine prioritizes matching the opening syllables/vowels against songs in the **active Setlist**.
4. Once matched:
   - In **Strictly Prepared Mode**, the engine tracks progress through the current slide and displays the upcoming slide slightly in advance based on the known structural order.
   - In **Audio-Based Mode**, at the end of a slide or structural part, the engine assigns prior probabilities to candidate next parts (using `default_order` + `transition_history`) and confirms the next part as soon as the singer utters the first syllable/vowel of that part.
5. After a song or part concludes, the application automatically updates the song's `transition_history` weights.

### WF-04: Spontaneous Out-of-Setlist Song Fallback
1. During the service, worship leaders spontaneously start singing a song **not** included in the active Setlist.
2. When the audio does not match any candidate in the active Setlist above the confidence threshold, the engine automatically expands its search to the **entire Song Database**.
3. Because human operators also take several seconds to find an unplanned song, a moderate detection delay (e.g., 1–3 seconds or first full phrase) is acceptable and tolerated for out-of-setlist fallback.
4. Once identified, the song becomes the active song in the session and follows standard tracking.

### WF-05: Silence, Unmatched Audio & Spontaneous Prayer/Improvisation
1. When the congregation stops singing, or when a worship leader sings an improvised/spontaneous verse not present in the song's text, or during spoken prayer/sermon:
2. The engine detects the absence of valid lyric matches.
3. The last matched text remains on screen only until the user-configurable **Text Hold Timeout** expires, or clears immediately if unmatched singing/speech is detected, outputting a completely **blank/transparent NDI frame**.

### WF-06: Minimal Operator Feedback ("Try Something Else")
1. The system is designed for **hands-free** operation.
2. However, if the system displays an incorrect slide or song, a human can trigger a single quick feedback action: **"The output is wrong, try something else"** (or a quick manual override).
3. Upon receiving this negative feedback signal:
   - The engine immediately suppresses the current faulty match, re-evaluates the audio buffer against the next highest-probability candidate (or blanks the screen if no runner-up meets the threshold).
   - If a manual correction/override is selected, that transition is recorded as a valid historical event to update `transition_history`.

---

## 5. Functional Requirements

### 5.1. Audio Input & Signal Processing (`FR-AUD`)

| ID | Requirement Title | Specification & Acceptance Criteria | Priority |
| :--- | :--- | :--- | :--- |
| **FR-AUD-01** | **Broadcast Stream Audio Input** | The system MUST accept audio input from standard OS audio devices representing a mixed, clear broadcast/video stream feed (e.g., USB audio interface, virtual audio cable, line-in). | Must Have (v1) |
| **FR-AUD-02** | **Microphone Audio Input** | The architecture MUST support capturing audio from a built-in laptop microphone or room microphone in acoustic environments with congregation reverb and accompaniment. | Future / Should Have |
| **FR-AUD-03** | **Mono & Stereo Channel Support** | The audio capture pipeline MUST support both mono and stereo input sources, including automatic downmixing of stereo channels to mono for analysis if required. | Must Have |
| **FR-AUD-04** | **No-Intro Immediate Detection** | The recognition engine MUST NOT rely on instrumental intros or spoken title announcements; it MUST detect singing starting abruptly on the first lyrics (including starting directly on a chorus). | Must Have |

### 5.2. Recognition & Probabilistic Matching Engine (`FR-REC`)

| ID | Requirement Title | Specification & Acceptance Criteria | Priority |
| :--- | :--- | :--- | :--- |
| **FR-REC-01** | **First-Syllable / Vowel Triggering** | Rather than waiting for full-sentence transcription, the engine MUST combine transition probability priors with acoustic/phonetic matching to identify the active song part on the first sung syllable or vowel sound. | Must Have |
| **FR-REC-02** | **Two-Tier Search Scope (Setlist + DB Fallback)** | The engine MUST first evaluate incoming audio against songs in the active Setlist. If confidence remains below threshold, it MUST automatically fall back to searching the entire Song Database (with higher latency tolerance). | Must Have |
| **FR-REC-03** | **Mode A: Strictly Prepared Mode** | When operating in Strictly Prepared Mode, the engine MUST use both the lyrics and the predetermined part order to display the upcoming slide slightly in advance of the first syllable of the next line. | Must Have |
| **FR-REC-04** | **Mode B: Audio-Based Mode** | When operating in Audio-Based Mode, the engine MUST NOT require a predetermined order; it MUST dynamically select any structural part (verse, repeated chorus, bridge) based on the first sung syllable weighted by probability priors, accepting a slight display delay. | Must Have |
| **FR-REC-05** | **Automatic Historical Learning** | The system MUST automatically update per-song historical transition weights (`transition_history`) based on actual sung paths and operator feedback/overrides. Users MUST NOT be required or allowed to manually edit raw probability weights. | Must Have |
| **FR-REC-06** | **Improvised Singing & Silence Suppression** | When no one is singing, or when a singer improvises lyrics not in the song text, the engine MUST NOT display guessed/hallucinated slides. It MUST clear the output to transparent after the configured hold duration. | Must Have |
| **FR-REC-07** | **Language-Specific Acoustic/Phonetic Models** | Each song is associated with a single language. The engine MUST support **Czech (`cs`)** initially, with modular phonetic/acoustic support for **English (`en`)** and **Spanish (`es`)**. | Must Have (`cs`), Should Have (`en`, `es`) |

### 5.3. Song Database & Content Management (`FR-DB`)

| ID | Requirement Title | Specification & Acceptance Criteria | Priority |
| :--- | :--- | :--- | :--- |
| **FR-DB-01** | **Custom Developer-Optimized Storage Format** | The song database MUST be stored locally in an offline, structured format chosen by the developer (e.g., SQLite, JSON/YAML files, or hybrid) supporting lyrics, structural parts, default order, and historical transition weights. | Must Have |
| **FR-DB-02** | **Structural Part Slide Isolation** | Users MUST be able to break song lyrics into slides/lines as desired, up to a full structural part (e.g., Verse, Chorus). **Constraint**: Lines from different structural parts (e.g., Chorus and Verse) MUST NEVER be combined on the same slide. | Must Have |
| **FR-DB-03** | **Single Language Per Song** | Each song record MUST have a single designated language (`1 Song = 1 Language`). Multi-language dual projection within a single song is out of scope. | Must Have |
| **FR-DB-04** | **Multi-Format Importer (FreeWorship XML First)** | The system MUST provide an import pipeline to ingest songs from external software, starting with **FreeWorship XML** format, and designed with pluggable parsers for other church software formats. | Must Have |
| **FR-DB-05** | **Decoupled Human-Readable Database Editor** | The song database MUST be maintainable via a human-readable interface. This editor MAY be a standalone application/tool that accesses only the song database without coupling to the live projection runtime. | Must Have |

### 5.4. NDI Output & Visual Stream (`FR-OUT`)

| ID | Requirement Title | Specification & Acceptance Criteria | Priority |
| :--- | :--- | :--- | :--- |
| **FR-OUT-01** | **NDI Stream with Alpha Channel** | The primary output of the live projection engine MUST be a standard NDI video stream with an **alpha channel (transparent background)** so that external software (e.g., OBS Studio) can composite and style the final broadcast/projection output. | Must Have |
| **FR-OUT-02** | **Minimal Text Rendering (No Complex Slide Designer)** | The application does NOT need a full custom slide designer/renderer initially; it only needs to render clean, legible text onto the transparent NDI frame for downstream consumption by OBS or similar mixers. | Must Have |
| **FR-OUT-03** | **Configurable Text Hold / Blank Timeout** | Users MUST be able to configure in settings how long the last active lyric slide remains displayed after singing stops before the NDI output transitions to a blank/transparent frame. | Must Have |

### 5.5. Runtime Interface & Operator Control (`FR-UI`)

| ID | Requirement Title | Specification & Acceptance Criteria | Priority |
| :--- | :--- | :--- | :--- |
| **FR-UI-01** | **Hands-Free First Operation** | During a service, the projection engine MUST run autonomously without requiring a dedicated human operator clicking through slides. | Must Have |
| **FR-UI-02** | **CLI-First / Headless Projection Capability** | The live projection engine MUST be architected so it can run as a lightweight CLI tool or background service first, decoupled from any heavy GUI. | Must Have |
| **FR-UI-03** | **"Wrong Output / Try Something Else" Trigger** | The runtime MUST expose a simple single-action feedback trigger (e.g., hotkey, CLI keybind, or simple webhook/button) allowing a human to signal *"The output is wrong, try something else"*, forcing immediate re-evaluation or blanking. | Must Have |

---

## 6. Non-Functional Requirements (`NFR`)

| ID | Category | Specification |
| :--- | :--- | :--- |
| **NFR-01** | **100% Offline Execution** | All audio processing, phonetic matching, database lookups, and NDI frame generation MUST run completely offline without any cloud API dependencies or internet connectivity. |
| **NFR-02** | **Hardware Footprint** | The entire live pipeline MUST run smoothly in real time on a **standard mid-end laptop** (e.g., standard multi-core CPU, 8–16 GB RAM, integrated or entry-level GPU) without thermal throttling or audio dropouts. |
| **NFR-03** | **OS Portability** | The software architecture and dependencies (audio capture, local inference/matching, NDI SDK bindings, database) MUST be cross-platform across **Windows, Linux, and macOS**. |
| **NFR-04** | **Recognition Latency** | - **Strictly Prepared Mode**: Next slide rendered slightly ahead of the target line (`< 0 ms` perceived lag).<br>- **Audio-Based Mode (In-Song Transition)**: Target `< 300–500 ms` from the first sung syllable/vowel to NDI frame update.<br>- **Out-of-Setlist Database Fallback**: Target `< 3,000 ms` from song start to identification. |
| **NFR-05** | **Modularity & Separation of Concerns** | The **Song Database & Editor**, **Import Pipelines**, **Audio & Probabilistic Matching Engine**, and **NDI Output Streamer** MUST be cleanly separated via well-defined interfaces/schemas so they can be developed, tested, and run independently. |

---

## 7. Proposed Technical Concepts (Guidance for Implementation Agents)

> [!NOTE]
> The following architectural notes are provided to guide technical design and implementation agents while preserving developer freedom on exact stack choices.

1. **Why Full STT Fails & How Phonetic Prefix Matching Works**:
   - Standard speech recognition (e.g., full Whisper decoding) waits for word/sentence context and struggles with polyphonic singing, elongated vowels, and music accompaniment.
   - Instead, because the candidate text space at any decision point is tiny (e.g., 3–6 structural parts in the current song, or 5–10 songs in the setlist), the matcher only needs to detect **Voice Activity (singing onset)** + **initial vowel/formant or phonetic prefix** (e.g., via a lightweight acoustic phoneme/CTC posteriors model or keyword-spotting lattice constrained strictly to the candidate lyric prefixes).
2. **Bayesian Transition Scoring**:
   - At any structural boundary, the probability of transitioning to candidate part $P_j$ given current part $P_i$ and acoustic observation $O_{t}$ (first syllable/vowel) is:
     $$P(P_j \mid P_i, O_t) \propto P(O_t \mid \text{prefix}(P_j)) \times P_{\text{prior}}(P_j \mid P_i)$$
   - Where $P_{\text{prior}}(P_j \mid P_i)$ blends the song's `default_order` with its learned `transition_history` counts.
3. **Database Format Recommendation**:
   - A human-readable file-per-song format (such as **YAML** or **JSON** with a strict JSON Schema, or **SQLite** backed by YAML import/export) allows version control, easy inspection by both humans and AI agents, and safe concurrent access by a standalone Database Editor and the CLI Projection Engine.

---

## 8. Out of Scope (Current Baseline)

- Custom visual slide designer, background video playback, or complex lower-third animations inside Voice2Screen (handled downstream by OBS Studio or video switchers via NDI alpha).
- Bilingual/multilingual slides within a single song (1 song = 1 language).
- Cloud-based speech recognition or internet-dependent features.
- Manual user editing of raw probability/Markov transition weights.
