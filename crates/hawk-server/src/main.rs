mod api;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use tokio::sync::Mutex;
use tracing::info;

use hawk_backend::{BackendPreference, HybridUmaBackend, UmaBudget, UmaPlacementPlan};
use hawk_gguf::ShardedGguf;
use hawk_model::{generate_synthetic_qwen4_gguf, sample_token, Qwen4Engine, SamplingParams, StepTelemetry};
use hawk_tokenizer::BpeTokenizer;

use crate::api::{build_router, ServerState};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Hybrid,
    Vulkan,
    Cpu,
}

impl From<CliBackend> for BackendPreference {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Hybrid => BackendPreference::HybridUma,
            CliBackend::Vulkan => BackendPreference::VulkanOnly,
            CliBackend::Cpu => BackendPreference::CpuOnly,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "hawk-llm",
    version,
    about = "Native Rust LLM Engine for AMD Ryzen 7 H 255 (Zen 4 AVX-512) + Radeon 780M (RDNA 3 Vulkan/ROCm) UMA 64GB/16GB, Qwen4 MoE, and Hermes Agent"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the OpenAI-compatible HTTP/SSE server ready for Hermes Agent
    Serve {
        /// Path to primary GGUF file (auto-discovers multi-shard files including Qwen4 PLE shard 2)
        #[arg(short, long)]
        model: PathBuf,
        /// Optional explicit path to external PLE n-gram table GGUF shard (--ple)
        #[arg(long)]
        ple: Option<PathBuf>,
        /// Model ID exposed on /v1/models (defaults to GGUF name or filename)
        #[arg(long)]
        model_id: Option<String>,
        /// Bind host address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind TCP port
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
        /// Runtime KV context cap (tokens). Recommended 32768-65536 for Hermes Agent on 16GB VRAM.
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        /// Optional Sliding-Window Attention cap for QSA layers at ultra-deep context
        #[arg(long)]
        swa_window: Option<usize>,
        /// Dedicated Radeon 780M VRAM carved out in BIOS (GiB)
        #[arg(long, default_value_t = 16.0)]
        vram_gib: f64,
        /// Total unified system RAM (GiB)
        #[arg(long, default_value_t = 64.0)]
        ram_gib: f64,
        /// Compute backend selection
        #[arg(long, value_enum, default_value_t = CliBackend::Hybrid)]
        backend: CliBackend,
        /// Enable optional Windows ROCm/HIP RDNA 3 WMMA prefill accelerator DLL if installed
        #[arg(long, default_value_t = true)]
        rocm: bool,
        /// CPU thread count override (defaults to physical cores = 8 on Ryzen 7 H 255)
        #[arg(long)]
        threads: Option<usize>,
        /// Optional Bearer API key for endpoint protection
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Inspect a GGUF checkpoint and print the Hawk-UMA 64GB/16GB placement plan
    Inspect {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long, default_value_t = 16.0)]
        vram_gib: f64,
        #[arg(long, default_value_t = 64.0)]
        ram_gib: f64,
    },
    /// Run a local prefill + decode benchmark (uses a synthetic 2-shard Qwen4 model if --model is omitted)
    Bench {
        #[arg(short, long)]
        model: Option<PathBuf>,
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long, default_value_t = 24)]
        tokens: usize,
        #[arg(long, value_enum, default_value_t = CliBackend::Hybrid)]
        backend: CliBackend,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Generate a 2-shard synthetic Qwen4 MoE (qwen4exp) GGUF checkpoint for testing
    GenTestModel {
        #[arg(short, long, default_value = "./synthetic-qwen4")]
        out_dir: PathBuf,
    },
    /// Print ready-to-use Hermes Agent (~/.hermes/config.yaml) provider configuration
    HermesConfig {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "qwen4-35b-a3b")]
        model_id: String,
    },
}

fn make_uma_budget(vram_gib: f64, ram_gib: f64) -> UmaBudget {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    UmaBudget {
        vram_total_bytes: (vram_gib * GIB) as u64,
        system_ram_total_bytes: (ram_gib * GIB) as u64,
        ..Default::default()
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Serve {
            model,
            ple,
            model_id,
            host,
            port,
            ctx,
            swa_window,
            vram_gib,
            ram_gib,
            backend,
            rocm,
            threads,
            api_key,
        } => {
            let gguf = Arc::new(ShardedGguf::open(&model, ple.as_deref())?);
            let tokenizer = Arc::new(BpeTokenizer::from_gguf(&gguf)?);
            let compute = Arc::new(HybridUmaBackend::initialize(backend.into(), threads, rocm)?);
            let budget = make_uma_budget(vram_gib, ram_gib);
            let engine = Arc::new(Qwen4Engine::load(gguf, compute, budget, ctx, swa_window)?);

            println!("{}", engine.uma_plan.format_summary());

            let resolved_id = model_id.unwrap_or_else(|| engine.config.name.clone());
            let state = Arc::new(ServerState {
                model_id: resolved_id.clone(),
                engine,
                tokenizer,
                inference_lock: Mutex::new(()),
                api_key,
                total_requests: AtomicU64::new(0),
                total_prompt_tokens: AtomicU64::new(0),
                total_completion_tokens: AtomicU64::new(0),
            });

            let app = build_router(state);
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            info!(
                "Hawk-LLM OpenAI/Hermes API listening on http://{addr}/v1 (model_id='{resolved_id}')"
            );
            let listener = tokio::net::TcpListener::bind(addr).await?;
            axum::serve(listener, app).await?;
        }
        Commands::Inspect {
            model,
            ple,
            vram_gib,
            ram_gib,
        } => {
            let gguf = ShardedGguf::open(&model, ple.as_deref())?;
            let cfg = hawk_model::ModelConfig::from_gguf(&gguf, 32_768, None);
            let budget = make_uma_budget(vram_gib, ram_gib);
            let plan = UmaPlacementPlan::build(&gguf, budget);
            let bd = gguf.memory_breakdown();

            println!("=== Hawk-LLM GGUF Model Inspection ===");
            println!("Name         : {}", cfg.name);
            println!("Architecture : {} ({:?})", gguf.architecture(), cfg.architecture);
            println!("Shards       : {}", gguf.shards.len());
            println!(
                "Topology     : {} layers ({} Gated DeltaNet + {} QSA), d={}, {}E top-{}, HC={} streams",
                cfg.num_layers,
                cfg.num_deltanet_layers(),
                cfg.num_qsa_layers(),
                cfg.hidden_size,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.num_hyper_streams
            );
            println!(
                "Context      : native {} tokens (FP16 KV = {:.1} KiB/tok)",
                cfg.native_context_length,
                cfg.kv_bytes_per_token_f16() as f64 / 1024.0
            );
            println!(
                "Tensors      : {} dense core, {} routed MoE, {} PLE, {} MTP",
                bd.dense_core_tensors, bd.moe_expert_tensors, bd.ple_tensors, bd.mtp_tensors
            );
            println!();
            println!("{}", plan.format_summary());
        }
        Commands::Bench {
            model,
            ple,
            tokens,
            backend,
            threads,
        } => {
            let (model_path, cleanup_dir) = match model {
                Some(p) => (p, None),
                None => {
                    let dir = std::env::temp_dir().join(format!("hawk_bench_{}", std::process::id()));
                    let (s1, _) = generate_synthetic_qwen4_gguf(&dir, "qwen4-bench")?;
                    (s1, Some(dir))
                }
            };

            let gguf = Arc::new(ShardedGguf::open(&model_path, ple.as_deref())?);
            let compute = Arc::new(HybridUmaBackend::initialize(backend.into(), threads, true)?);
            let engine = Qwen4Engine::load(gguf, compute.clone(), UmaBudget::default(), 4096, None)?;

            println!("=== Hawk-LLM Benchmark ===");
            println!(
                "Hardware : {} | SIMD={} | Threads={} | Vulkan={} | ROCm={}",
                compute.hardware.cpu_brand,
                compute.cpu.simd_name(),
                compute.cpu.num_threads,
                compute.vulkan.is_some(),
                compute.rocm.is_some(),
            );
            println!("{}", engine.uma_plan.format_summary());

            let mut state = engine.create_state();
            let mut tel = StepTelemetry::default();
            let prompt = [1u32, 10, 11, 12, 13, 14, 15, 16];
            let mut logits = engine.prefill(&prompt, &mut state, Some(&mut tel))?;
            let mut rng = 7u64;
            for _ in 0..tokens {
                let tok = sample_token(&logits, &SamplingParams::default(), &prompt, &mut rng);
                logits = engine.forward_token(tok, &mut state, Some(&mut tel))?;
            }

            println!(
                "Prefill  : {} tokens in {:.2} ms ({:.1} tok/s)",
                tel.prefill_tokens,
                tel.prefill_ms,
                tel.prefill_tokens as f64 / (tel.prefill_ms / 1000.0).max(1e-6)
            );
            println!(
                "Decode   : {} tokens in {:.2} ms ({:.1} tok/s)",
                tel.decode_tokens,
                tel.decode_ms,
                tel.decode_tok_per_sec()
            );
            println!(
                "Qwen4    : {} routed experts evaluated | {} PLE RAM-mmap lookups",
                tel.routed_experts_invoked, tel.ple_lookups
            );

            if let Some(dir) = cleanup_dir {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
        Commands::GenTestModel { out_dir } => {
            let (s1, s2) = generate_synthetic_qwen4_gguf(&out_dir, "qwen4-synthetic")?;
            println!("Generated 2-shard synthetic Qwen4 MoE checkpoint:");
            println!("  Shard 1 (Body Q4_K/Q8_0) : {}", s1.display());
            println!("  Shard 2 (PLE Table Q8_0) : {}", s2.display());
        }
        Commands::HermesConfig {
            host,
            port,
            model_id,
        } => {
            println!(
                r#"# Paste into ~/.hermes/config.yaml (WSL2 / Windows -> Hawk-LLM local server)
# Note: From WSL2 reaching Windows host, replace 127.0.0.1 with your Windows host IP if mirrored networking is disabled.

model:
  provider: custom
  default: "{model_id}"
  base_url: "http://{host}:{port}/v1"
  api_key: "hawk-local"
  context_length: 32768
  tool_calling: true
  extra_body:
    reasoning_effort: "high"
"#
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn http_request(addr: SocketAddr, raw_req: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(raw_req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    #[tokio::test]
    async fn openai_hermes_endpoints_respond_correctly() {
        let tmp = std::env::temp_dir().join(format!("hawk_srv_test_{}", std::process::id()));
        let (s1, _) = generate_synthetic_qwen4_gguf(&tmp, "qwen4-srv").unwrap();
        let gguf = Arc::new(ShardedGguf::open(&s1, None).unwrap());
        let tokenizer = Arc::new(BpeTokenizer::from_gguf(&gguf).unwrap());
        let compute =
            Arc::new(HybridUmaBackend::initialize(BackendPreference::CpuOnly, Some(2), false).unwrap());
        let engine =
            Arc::new(Qwen4Engine::load(gguf, compute, UmaBudget::default(), 2048, None).unwrap());

        let state = Arc::new(ServerState {
            model_id: "qwen4-35b-a3b-test".into(),
            engine,
            tokenizer,
            inference_lock: Mutex::new(()),
            api_key: None,
            total_requests: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
        });

        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. GET /health
        let health = http_request(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(health.contains("200 OK"), "Health failed: {health}");
        assert!(health.contains("\"ple_active\":true"));

        // 2. GET /v1/models
        let models = http_request(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(models.contains("qwen4-35b-a3b-test"), "Models failed: {models}");
        assert!(models.contains("\"supports_tool_calling\":true"));

        // 3. POST /v1/chat/completions (non-streaming with Hermes tools & reasoning_effort)
        let body = serde_json::json!({
            "model": "qwen4-35b-a3b-test",
            "messages": [{"role": "user", "content": "Hello Hawk"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }],
            "max_tokens": 4,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "stream": false
        })
        .to_string();
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let chat_resp = http_request(addr, &chat_req).await;
        assert!(chat_resp.contains("200 OK"), "Chat failed: {chat_resp}");
        assert!(chat_resp.contains("\"object\":\"chat.completion\""));
        assert!(chat_resp.contains("\"decode_tok_per_sec\""));

        // 4. POST /v1/chat/completions (SSE streaming for Hermes Agent)
        let body_sse = serde_json::json!({
            "model": "qwen4-35b-a3b-test",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "stream": true
        })
        .to_string();
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_sse.len(),
            body_sse
        );
        let sse_resp = http_request(addr, &sse_req).await;
        assert!(sse_resp.contains("text/event-stream"), "SSE failed: {sse_resp}");
        assert!(sse_resp.contains("data: [DONE]"), "Missing SSE [DONE]: {sse_resp}");

        server_task.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
