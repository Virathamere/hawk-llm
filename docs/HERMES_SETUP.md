# Connecter Hermes Agent à Hawk-LLM (Windows + WSL2)

[Hermes Agent](https://www.hermes-agent.org/) (Nous Research) communique avec un LLM local via une API compatible OpenAI (`/v1/chat/completions`, `/v1/models`) supportant le **tool calling parallèle**, le **streaming SSE** et un **contexte suffisant** (≥ 32k tokens recommandé).

---

## 1. Démarrer le serveur Hawk-LLM sous Windows

### Avec Qwen4-35B-A3B (2 shards GGUF : corps Q4_K_M / IQ4_XS + table PLE)

Place les deux shards dans le même dossier (ex. `D:\Models\Qwen4-35B-A3B\`) :
- `Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf` (corps 35B)
- `Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf` (table PLE 20.5B — détectée automatiquement !)

Lance le serveur :

```powershell
.\scripts\run-qwen4-hermes.ps1 `
  -ModelPath "D:\Models\Qwen4-35B-A3B\Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf" `
  -ModelId "qwen4-35b-a3b" `
  -ContextLength 32768
```

*(Optionnel : si ta table PLE est dans un fichier séparé nommé différemment, ajoute `-PlePath "D:\Models\engram_bf16.gguf"`.)*

### Vérifier la santé et le plan mémoire Hawk-UMA

```powershell
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/metrics
```

---

## 2. Configurer Hermes Agent

Génère automatiquement le bloc YAML via la CLI :

```powershell
.\target\release\hawk-llm.exe hermes-config --port 8080 --model-id qwen4-35b-a3b
```

Copie dans `~/.hermes/config.yaml` (sous WSL2 ou Windows) :

```yaml
model:
  provider: custom
  default: "qwen4-35b-a3b"
  base_url: "http://127.0.0.1:8080/v1"
  api_key: "hawk-local"
  context_length: 32768
  tool_calling: true
  extra_body:
    reasoning_effort: "high"
```

> **Astuce WSL2 → Windows** :
> - Si `networkingMode=mirrored` est activé dans `%USERPROFILE%\.wslconfig`, `http://127.0.0.1:8080/v1` fonctionne directement depuis WSL2.
> - Sinon, lance Hawk-LLM avec `--host 0.0.0.0` et utilise l'IP de l'hôte Windows (`ip route | grep default | awk '{print $3}'`).

---

## 3. Ce que Hawk-LLM gère nativement pour Hermes

- **Format ChatML Qwen4 + balises `<tools>` / `<tool_call>` / `<tool_response>`** injecté automatiquement à partir du champ OpenAI `tools`.
- **Parallel Tool Calling** : plusieurs balises `<tool_call>...</tool_call>` dans un même tour sont parsées en un tableau `tool_calls` OpenAI avec `finish_reason: "tool_calls"` et identifiants `call_<uuid>` uniques.
- **Séparation propre du raisonnement (`reasoning_effort`)** : les niveaux Qwen4 `"off"`, `"low"`, `"high"`, `"xhigh"` sont supportés via `reasoning_effort` ou `chat_template_kwargs.reasoning_effort`. Le contenu `<think>...</think>` est isolé dans `reasoning_content` (et `delta.reasoning_content` en SSE) sans jamais polluer les arguments JSON des outils.
- **Streaming SSE complet** (`stream: true`) avec chunks `delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `usage` final et terminateur `data: [DONE]`.
