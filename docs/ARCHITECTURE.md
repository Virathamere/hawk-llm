# Hawk-LLM — Architecture Technique (Ryzen 7 H 255 + Radeon 780M + Qwen4 MoE)

## 1. Contraintes matérielles de l'APU AMD Hawk Point-H

| Composant | Caractéristique | Impact sur l'inférence LLM |
|---|---|---|
| **CPU** | AMD Ryzen 7 H 255 (Zen 4, 8 cœurs / 16 threads, 3.8–4.9 GHz) | **AVX-512F / VNNI / BF16 complet** → idéal pour déquantifier et évaluer les experts MoE résidents en RAM système. On fixe par défaut **8 threads physiques** pour éviter la contention L1/L2 du SMT pendant le décodage memory-bound. |
| **iGPU** | AMD Radeon 780M (RDNA 3 / `gfx1103`, 12 CUs, 768 shaders, Wave32, WMMA) | Excellent en **prefill** (compute-bound) et sur les couches denses résidentes en VRAM. |
| **Mémoire unifiée (UMA)** | **64 Go DDR5/LPDDR5x** dont **16 Go pré-alloués en VRAM** | CPU et iGPU partagent le même bus mémoire (~80–120 Go/s). Il faut éviter toute copie inutile RAM ↔ VRAM et exploiter les heaps Vulkan `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`. |

---

## 2. Placement Mémoire Hawk-UMA pour Qwen4-35B-A3B (`qwen4exp`)

`Qwen4-35B-A3B` combine :
- **~35B de paramètres dans le corps du modèle** (~3.8B actifs/token) :
  - 40 couches hybrides **3:1** : **30 couches Gated DeltaNet** (état récurrent O(1)) + **10 couches Qwen Sparse Attention (QSA)** (KV cache FP16 = 25 KiB/token → ~0.8 Go pour 32k tokens).
  - **4 flux Hyper-Connections** (`hc_*`) maintenus en haute précision (F32/BF16).
  - **256 experts routés (Top-8)** + **1 expert partagé gaté**.
- **~20.5B de paramètres dans la table PLE** (*Per-Layer N-gram Embeddings* / Engram), souvent distribuée en Shard 2 (`*-00002-of-00002.gguf`).

### Stratégie à 4 niveaux (`crates/hawk-backend/src/uma_planner.rs`)

```
┌────────────────────────────────────────────────────────────────────────────┐
│ VRAM Dédiée Radeon 780M : 16.0 Go                                          │
│  ├─ Réserve Windows WDDM + scratch buffers : 1.5 Go                        │
│  ├─ Réserve KV Cache QSA + États DeltaNet  : 2.0 Go (~64k ctx FP16)        │
│  ├─ Tier 0 (VRAM Core — ~3–5 Go)           : QSA, DeltaNet, Hyper-Conn,    │
│  │                                           Shared Experts, Router, Norms │
│  └─ Tier 1 (VRAM Hot MoE — ~7–9 Go)        : Premières couches d'experts   │
│                                              routés exécutées sur 780M     │
├────────────────────────────────────────────────────────────────────────────┤
│ RAM Système Hôte : 48.0 Go                                                 │
│  ├─ Tier 2 (RAM MoE — ~8–15 Go)            : Experts routés restants       │
│  │                                           exécutés par Zen 4 AVX-512    │
│  └─ Tier 3 (RAM mmap PLE — ~10–40 Go)      : Table PLE 20.5B (0 octet VRAM)│
│                                              hachage 64-bit XOR + gather   │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Choix des Backends (Vulkan RDNA 3 + ROCm/HIP optionnel + Zen 4 AVX-512)

1. **Vulkan Compute (`crates/hawk-backend/src/vulkan_rdna3.rs`)** :
   - Charge dynamiquement `vulkan-1.dll` via `ash::Entry::load()` (aucun lien statique requis).
   - Compile nos 6 shaders WGSL (`kernels/vulkan/*.wgsl`) directement en **SPIR-V en pur Rust** via `naga` (zéro installation de Vulkan SDK / `glslc` requise sous Windows !).
   - Shaders optimisés Wave32 (`@workgroup_size(64, 1, 1)` = 2× Wave32 avec réduction LDS) pour `F32`, `Q8_0`, `Q4_K`, `RMSNorm`, `SwiGLU` et `Gated DeltaNet` (avec porte de sortie **sigmoid** spécifique à Qwen4).
2. **ROCm / HIP WMMA optionnel (`kernels/hip/qwen4_wmma_gfx1103.hip`)** :
   - Exploite l'intrinsèque RDNA 3 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` pour accélérer le prefill de gros prompts (+15 à +22 % sur `gfx1103`).
   - Chargé dynamiquement (`hawk_rocm_gfx1103.dll`) via `libloading` avec bascule transparente vers Vulkan si absent.
3. **CPU Zen 4 AVX-512 (`crates/hawk-backend/src/cpu_avx512.rs`)** :
   - Kernels fusionnés déquantification + produit scalaire en `AVX-512F + FMA` (`_mm512_fmadd_ps`, `_mm512_cvtepi8_epi32`, `_mm512_cvtepu8_epi32`) sans tampon intermédiaire.
   - Supporte `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## 4. Pipeline `qwen4exp` (`crates/hawk-model`)

- **Hyper-Connections (`hc_collapse` / `hc_update`)** : 4 flux résiduels persistants mixés avant et après chaque bloc Attention/DeltaNet et FFN.
- **PLE (`crates/hawk-model/src/ple.rs`)** : hachage 64-bit SplitMix64 + XOR des bigrammes/trigrammes sur CPU hôte → lecture directe `mmap` en RAM → lissage conv1d causal dilaté.
- **Gated DeltaNet (`forward_gated_deltanet`)** : conv1d causale depthwise → normalisation L2 de Q/K → mise à jour récurrente delta-rule $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^T k_t)^T$ → porte de sortie **sigmoid** (différence numérique clé par rapport à Qwen3.5 qui utilisait SiLU).
- **QSA (`forward_qsa`)** : GQA avec QK-Norm, RoPE 1M, cache KV FP16 compact et support optionnel de fenêtre glissante (`--swa-window`) pour garder le décodage rapide à 100k+ tokens.
- **MTP (`draft_mtp_token`)** : tête de prédiction multi-tokens lisant l'intégralité des 4 flux Hyper-Connections.
