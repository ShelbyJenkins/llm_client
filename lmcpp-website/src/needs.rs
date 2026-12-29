/// How well an engine covers a need, with a note where that needs explaining.
#[derive(Clone, Copy, PartialEq)]
pub struct Answer {
    pub fit: Fit,
    pub note: &'static str,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Fit {
    Yes,
    Limits,
    No,
}

#[derive(PartialEq)]
pub struct Need {
    pub label: &'static str,
    /// In the order of [`Need::ENGINES`].
    pub answers: [Answer; 4],
}

impl Need {
    /// lmcpp comes first. A phone may break the second name before its dot.
    pub const ENGINES: [&str; 4] = ["lmcpp", "mistral.\u{200b}rs", "Ollama", "vLLM"];
}

pub struct Group {
    pub name: &'static str,
    /// What all engines can do.
    pub shared: &'static str,
    pub needs: &'static [Need],
}

/// Needs that often come together, by their labels.
pub struct Example {
    pub name: &'static str,
    pub needs: &'static [&'static str],
}

impl Example {
    pub const ALL: [Self; 5] = [
        Self {
            name: "Desktop app, Mac and Windows",
            needs: &[
                "One build for PCs with and without NVIDIA",
                "NVIDIA users need only the driver",
                "NVIDIA on Windows",
                "Apple silicon",
                "CPU only, Linux or Windows x64",
                "Installs and starts the engine",
            ],
        },
        Self {
            name: "Search and reranking",
            needs: &["Embeddings", "Reranking"],
        },
        Self {
            name: "Voice assistant",
            needs: &["Speech to text", "Text to speech"],
        },
        Self {
            name: "Service for many users",
            needs: &["NVIDIA on Linux", "Many users at once", "API keys"],
        },
        Self {
            name: "App for PCs with AMD cards",
            needs: &["AMD graphics cards"],
        },
    ];
}
impl Group {
    pub const ALL: [Self; 3] = [
        Self {
            name: "Building and shipping your app",
            shared: "With all four, the model is a separate file.",
            needs: &[
                need(
                    "Installs and starts the engine",
                    [
                        yes(""),
                        limits("Built in, NVIDIA needs the CUDA toolkit"),
                        limits("You bundle and start it"),
                        limits("You script its Python install"),
                    ],
                ),
                need(
                    "One build for PCs with and without NVIDIA",
                    [
                        yes("Checks when it starts"),
                        no("Chosen when you compile"),
                        yes("Checks when it starts"),
                        no("Separate packages"),
                    ],
                ),
                need(
                    "No CUDA toolkit for the developer",
                    [
                        yes(""),
                        limits("Needed for NVIDIA support"),
                        yes(""),
                        yes(""),
                    ],
                ),
                need(
                    "NVIDIA users need only the driver",
                    [
                        yes("Downloads NVIDIA’s libraries"),
                        limits("If you ship NVIDIA’s libraries"),
                        yes(""),
                        limits("Linux only"),
                    ],
                ),
                need(
                    "First start without internet",
                    [
                        limits("If you ship the server yourself"),
                        yes(""),
                        limits("If you bundle it"),
                        limits("If you ship its Python setup"),
                    ],
                ),
                need(
                    "Survives an engine crash",
                    [yes(""), no("Its server does"), yes(""), yes("")],
                ),
                need(
                    "One executable, no second process",
                    [
                        no(""),
                        limits("Not with CUDA, which adds libraries"),
                        no(""),
                        no("Needs Python and PyTorch"),
                    ],
                ),
                need(
                    "Typed Rust API",
                    [
                        limits("Chat is plain JSON"),
                        yes(""),
                        no("Community crate ollama-rs"),
                        limits("Official vllm-proto, without chat"),
                    ],
                ),
                need(
                    "Blocking Rust API",
                    [yes(""), limits("Chat only"), no(""), no("")],
                ),
                need(
                    "Async Rust API",
                    [
                        no(""),
                        yes(""),
                        no("Community crate ollama-rs"),
                        limits("Official vllm-proto, without chat"),
                    ],
                ),
            ],
        },
        Self {
            name: "Hardware",
            shared: "All four can also split one model over several graphics cards.",
            needs: &[
                need(
                    "NVIDIA on Linux",
                    [
                        yes(""),
                        limits("RTX 30 or newer, crate needs the CUDA toolkit"),
                        yes(""),
                        yes("RTX 20 or newer"),
                    ],
                ),
                need(
                    "NVIDIA on Windows",
                    [
                        yes(""),
                        limits("CUDA crash reported in 0.9.5"),
                        yes(""),
                        limits("Through WSL or a community fork"),
                    ],
                ),
                need(
                    "NVIDIA on ARM Linux",
                    [
                        limits("Source build, untested"),
                        limits("DGX Spark yes, Jetson no"),
                        yes(""),
                        yes("Jetson less tested"),
                    ],
                ),
                need(
                    "Apple silicon",
                    [
                        yes(""),
                        yes(""),
                        yes(""),
                        limits("Separate plugin vllm-metal"),
                    ],
                ),
                need(
                    "AMD graphics cards",
                    [
                        limits("Through Vulkan, untested"),
                        no("Runs on the CPU"),
                        yes(""),
                        limits("Linux only, RX 7900 or newer"),
                    ],
                ),
                need(
                    "Intel graphics cards",
                    [
                        limits("Through Vulkan, untested"),
                        no("Runs on the CPU"),
                        yes(""),
                        limits("Linux only, Arc and data center"),
                    ],
                ),
                need(
                    "CPU only, Linux or Windows x64",
                    [yes(""), yes(""), yes(""), limits("Linux only")],
                ),
                need(
                    "CPU only, ARM Linux",
                    [limits("Source build, untested"), yes(""), yes(""), yes("")],
                ),
                need(
                    "Windows on ARM",
                    [
                        limits("Source build, untested"),
                        no(""),
                        yes(""),
                        no("Only a community fork"),
                    ],
                ),
                need(
                    "Intel Macs",
                    [
                        no(""),
                        limits("Source build, CPU only"),
                        limits("CPU only"),
                        no(""),
                    ],
                ),
                need(
                    "Model bigger than the graphics card",
                    [
                        yes(""),
                        yes(""),
                        yes(""),
                        limits("Set by hand, CPU does no work"),
                    ],
                ),
                need(
                    "One model over several computers",
                    [
                        no(""),
                        limits("NVIDIA only, or a source build"),
                        no(""),
                        yes(""),
                    ],
                ),
            ],
        },
        Self {
            name: "Features",
            shared: "All four stream answers, understand images, handle chat with tool calls, keep answers to a JSON schema, take several requests at once, and can offer an address that works like OpenAI’s and Anthropic’s. llama.cpp labels multimodal input experimental.",
            needs: &[
                need(
                    "Many users at once",
                    [
                        limits("You set the number, context is split"),
                        yes("32 by default"),
                        limits("One by default"),
                        yes("Its main purpose"),
                    ],
                ),
                need(
                    "Embeddings",
                    [yes(""), limits("Two model families"), yes(""), yes("")],
                ),
                need("Reranking", [yes(""), no(""), no(""), yes("")]),
                need(
                    "Audio as input",
                    [
                        yes("Recordings with a matching projector"),
                        limits("Three model families"),
                        yes(""),
                        yes("Over 20 model types"),
                    ],
                ),
                need(
                    "Video as input",
                    [
                        limits("Needs ffmpeg and ffprobe"),
                        limits("Some models, needs ffmpeg"),
                        no(""),
                        yes("Over 40 model types"),
                    ],
                ),
                need(
                    "Speech to text",
                    [
                        yes(""),
                        limits("Voxtral, through chat"),
                        limits("WAV files only"),
                        yes("About 20 model types"),
                    ],
                ),
                need(
                    "Text to speech",
                    [
                        yes("13 text-to-speech models"),
                        limits("Dia only"),
                        limits("Few models"),
                        limits("Separate project vLLM-Omni"),
                    ],
                ),
                need(
                    "Image generation",
                    [
                        no(""),
                        limits("FLUX.1 only"),
                        no(""),
                        limits("Separate project vLLM-Omni"),
                    ],
                ),
                need(
                    "Your own grammar",
                    [
                        yes(""),
                        yes("Regular expressions too"),
                        no("JSON schema only"),
                        yes("Regular expressions too"),
                    ],
                ),
                need(
                    "Runs tools for you",
                    [
                        no(""),
                        yes("Callbacks, MCP, web search"),
                        limits("Web search, in its cloud"),
                        limits("Search, Python, shell, needs setup"),
                    ],
                ),
                need(
                    "Switching LoRA adapters",
                    [yes(""), limits("Not for Llama GGUF files"), no(""), yes("")],
                ),
                need(
                    "Saving processed prompts",
                    [
                        yes("Manual saves or an experimental disk cache"),
                        no(""),
                        limits("MLX models only"),
                        limits("GPU only, set up at start"),
                    ],
                ),
                need(
                    "Speculative decoding",
                    [yes(""), limits("Few models, GPU only"), yes(""), yes("")],
                ),
                need(
                    "Model downloads",
                    [no("You give it a file"), yes(""), yes(""), yes("")],
                ),
                need(
                    "Original Hugging Face files",
                    [no("GGUF only"), yes(""), limits("Import first"), yes("")],
                ),
                need(
                    "AWQ, GPTQ and FP8 models",
                    [
                        no("GGUF only"),
                        limits("GPTQ and AWQ on NVIDIA only"),
                        limits("Some FP8 only"),
                        yes("All on NVIDIA, some on AMD, Intel"),
                    ],
                ),
                need(
                    "GGUF files",
                    [
                        yes(""),
                        yes("34 model types"),
                        yes(""),
                        limits("Experimental plugin"),
                    ],
                ),
                need(
                    "Several models, loaded on request",
                    [
                        limits("One server per model"),
                        yes(""),
                        yes(""),
                        limits("One server per model"),
                    ],
                ),
                need(
                    "Chat page in the browser",
                    [
                        yes("With a downloaded server"),
                        yes(""),
                        no("Desktop app instead"),
                        no("Terminal chat instead"),
                    ],
                ),
                need(
                    "API keys",
                    [no(""), no(""), no(""), limits("Some addresses stay open")],
                ),
            ],
        },
    ];
}

const fn need(label: &'static str, answers: [Answer; 4]) -> Need {
    Need { label, answers }
}

const fn yes(note: &'static str) -> Answer {
    Answer {
        fit: Fit::Yes,
        note,
    }
}

const fn limits(note: &'static str) -> Answer {
    Answer {
        fit: Fit::Limits,
        note,
    }
}

const fn no(note: &'static str) -> Answer {
    Answer { fit: Fit::No, note }
}
