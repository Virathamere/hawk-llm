# Hawk-LLM

**Moteur d'inférence LLM 100 % natif en Rust**, conçu sur mesure pour les APU **AMD Ryzen 7 H 255 (Zen 4 AVX-512)** + **Radeon 780M (RDNA 3 `gfx1103`)** en mémoire unifiée (**64 Go RAM dont 16 Go VRAM**), ciblant **Qwen4 MoE (`qwen4exp`, ex. `Qwen4-35B-A3B`)** sous **Windows 11** avec une API OpenAI prête pour **Hermes Agent**.

---

## Pourquoi Rust + Vulkan RDNA 3 (+ ROCm optionnel) + AVX-512 ?

- **Zéro garbage collector & contrôle mémoire bas niveau** : chargement GGUF multi-shards en **zero-copy `mmap`**, placement mémoire déterministe sur l'UMA 64 Go / 16 Go, et serveur HTTP/SSE asynchrone ultra-léger (`tokio` + `axum`).
- **Radeon 780M (RDNA 3 / `gfx1103`) sans friction sous Windows** :
  - **Vulkan Compute (`ash`)** avec shaders WGSL compilés en **SPIR-V en pur Rust** via `naga` (zéro installation de Vulkan SDK requise !) et détection des heaps UMA zero-copy (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`).
  - **Accélérateur ROCm/HIP WMMA optionnel** (`kernels/hip/qwen4_wmma_gfx1103.hip`) chargé dynamiquement (`hawk_rocm_gfx1103.dll`) pour booster le prefill de longs prompts, avec fallback transparent sur Vulkan.
- **Ryzen 7 H 255 (Zen 4)** : intrinsics **AVX-512F + FMA** fusionnés (déquantification + produit scalaire `Q4_K`, `Q8_0`, `F32` sans tampon intermédiaire) sur un pool Rayon calibré aux **8 cœurs physiques** pour exécuter les experts MoE résidents en RAM à pleine bande passante DDR5/LPDDR5x.

---

## Fonctionnalités clés

- **Architecture Qwen4 MoE (`qwen4exp`) complète** :
  - Chargement GGUF v2/v3 multi-shards automatique (Shard 1 corps 35B + Shard 2 table PLE 20.5B) + option `--ple`.
  - **4 flux Hyper-Connections** (`hc_*`) maintenus en haute précision.
  - **PLE (*Per-Layer N-gram Embeddings*) 100 % en RAM `mmap`** (0 octet de VRAM consommé) avec hachage 64-bit XOR côté hôte et convolution causale dilatée.
  - **30 couches Gated DeltaNet** (état récurrent O(1) + porte de sortie **sigmoid** conforme à Qwen4) + **10 couches Qwen Sparse Attention (QSA)** (QK-Norm, RoPE 1M, KV cache FP16 compact, option `--swa-window`).
  - **MoE 256 experts Top-8 + Expert partagé gaté** + support **MTP** (*Multi-Token Prediction*) lisant les 4 flux Hyper-Connections.
  - Formats de quantification : `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.
- **Optimisations performance v0.2 intégrées dès le départ** :
  - **Cache VRAM Vulkan persistant + arène scratch pré-mappée** : les tenseurs Tier 0/1 sont pré-uploadés **une seule fois** au chargement (zéro `vkAllocateMemory` / `vkCreateBuffer` par token).
  - **Prefill batché (`--ubatch 256`) + MoE Expert Bucketing** : regroupe les tokens du batch par expert actif pour ne lire les poids de chaque expert qu'une seule fois, exécuté en GEMM 4-tokens Vulkan RDNA 3 (`gemm_q4_k`/`gemm_q8_0`/`gemm_f32`), ROCm WMMA optionnel, ou micro-kernel **AVX-512 4-way** sur Zen 4.
  - **Décodage spéculatif MTP lossless (`--mtp`)** : vérifie `[t1, t2_draft]` en une passe batchée avec rollback exact de l'état DeltaNet/KV en cas de rejet (+30–50 % en code & tool calls JSON).
  - **Cache KV Q8_0 (`--kv-quant q8-0`)** : divise par ~2 la VRAM consommée par le contexte QSA (~13,3 Ko/tok au lieu de 25 Ko/tok).
  - **Prefix Cache multi-tours pour Hermes Agent (`--prefix-cache-slots 2`)** : snapshot de l'état hybride complet (KV QSA + matrices récurrentes DeltaNet + état PLE) pour réutiliser >95 % du prompt système/outils entre deux appels d'outils !
- **Planificateur Hawk-UMA 64 Go / 16 Go** :
  - Garde en VRAM (16 Go - 1.5 Go WDDM - 2 Go KV/DeltaNet) le cœur dense + les experts MoE prioritaires, déporte le surplus d'experts sur les 8 cœurs Zen 4 AVX-512 et laisse la table PLE en RAM `mmap`.
- **API OpenAI native pour Hermes Agent** :
  - `/v1/chat/completions` (JSON + **SSE streaming**), `/v1/completions`, `/v1/models`, `/v1/metrics`, `/health`.
  - Tokenizer BPE natif chargé directement depuis les métadonnées GGUF.
  - **Tool calling parallèle** (`<tool_call>...</tool_call>`), **`reasoning_effort`** (`off` / `low` / `high` / `xhigh`), séparation propre de `reasoning_content`.

---

## Structure du workspace

| Crate / Dossier | Rôle |
|---|---|
| `crates/hawk-gguf` | Parseur/writer GGUF v3 multi-shards `mmap`, codecs `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`IQ4_NL`/`IQ4_XS`/`F16`/`BF16` |
| `crates/hawk-backend` | Détection CPU Zen 4 AVX-512, backend Vulkan RDNA 3 (`ash` + `naga`), loader ROCm/HIP WMMA, planificateur Hawk-UMA 64G/16G |
| `crates/hawk-model` | Graphe d'inférence Qwen4 MoE (`qwen4exp`), PLE mmap, Gated DeltaNet, QSA + RoPE, MoE, MTP et générateur GGUF synthétique 2 shards |
| `crates/hawk-tokenizer` | Tokenizer BPE natif GGUF, template ChatML Qwen4/Hermes, parseur `<think>` + `<tool_call>` parallèle |
| `crates/hawk-server` | Serveur HTTP/SSE `axum` compatible Hermes Agent et CLI `hawk-llm` |
| `kernels/vulkan/*.wgsl` | Shaders compute RDNA 3 Wave32 (`matvec_f32`, `matvec_q8_0`, `matvec_q4_k`, `rmsnorm`, `swiglu`, `deltanet_step`) |
| `kernels/hip/qwen4_wmma_gfx1103.hip` | Kernel HIP RDNA 3 WMMA 16×16×16 FP16 optionnel pour prefill Windows ROCm |
| `scripts/` | Scripts PowerShell de compilation Windows (`znver4` AVX-512), ROCm optionnel et lancement Qwen4 + Hermes |

---

## Compilation & Utilisation sur Windows 11 (Ryzen 7 H 255 + 780M)

### Prérequis
- [Rustup / Cargo](https://rustup.rs/) (avec MSVC Build Tools)
- Pilote **AMD Adrenalin** à jour (fournit `vulkan-1.dll` nativement — aucun Vulkan SDK requis)
- *(Optionnel)* AMD ROCm HIP SDK si tu veux aussi compiler `hawk_rocm_gfx1103.dll`

### 1. Compiler avec les optimisations Zen 4 AVX-512

```powershell
.\scripts\build-windows.ps1
```

### 2. Tester immédiatement sans télécharger 35 Go (modèle Qwen4 synthétique 2 shards)

```powershell
.\target\release\hawk-llm.exe bench
```

### 3. Inspecter un vrai checkpoint `Qwen4-35B-A3B` et voir le plan UMA 64 Go / 16 Go

```powershell
.\target\release\hawk-llm.exe inspect --model "D:\Models\Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
```

### 4. Lancer le serveur API pour Hermes Agent

```powershell
.\scripts\run-qwen4-hermes.ps1 -ModelPath "D:\Models\Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
```

Puis suis [`docs/HERMES_SETUP.md`](docs/HERMES_SETUP.md) pour connecter Hermes Agent en 30 secondes !

---

## Documentation détaillée

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Placement Hawk-UMA 64 Go/16 Go, maths `qwen4exp`, split Vulkan/ROCm/AVX-512
- [`docs/HERMES_SETUP.md`](docs/HERMES_SETUP.md) — Guide pas à pas de connexion avec Hermes Agent sous Windows / WSL2
