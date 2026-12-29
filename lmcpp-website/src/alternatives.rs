use dioxus::prelude::*;

#[component]
pub fn Alternatives() -> Element {
    let tag = crate::page::Code::LLAMA_CPP_TAG;
    rsx! {
        section { id: "else", class: "white",
            div {
                div { class: "intro",
                    h1 { "When to pick something else" }
                    p {
                        "lmcpp makes blocking calls and loads one local GGUF model per server. It supports Linux x64, Windows x64 and Macs with Apple silicon, and has no API keys or TLS. The first start needs internet access unless you supply a server binary."
                    }
                }
                div { class: "options",
                    Alternative {
                        name: "mistral.rs",
                        href: "https://github.com/EricLBuehler/mistral.rs",
                        "You want async Rust, the engine inside your program (a single executable on Macs and without CUDA), answers as your own Rust types, image generation, or models straight from their Hugging Face files."
                    }
                    Alternative {
                        name: "llama-server",
                        href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/tools/server/README.md",
                        "The server has its own computer or container, serves programs in several languages, switches between models, or needs API keys or the ROCm, SYCL or OpenVINO builds for AMD and Intel."
                    }
                    Alternative {
                        name: "llama-server, the Rust crate",
                        href: "https://crates.io/crates/llama-server",
                        "You want async Rust that downloads and starts llama-server, and will bring your own request types."
                    }
                    Alternative { name: "Ollama", href: "https://ollama.com",
                        "Your users should pick models by name, or several programs share one service."
                    }
                    Alternative {
                        name: "vLLM",
                        href: "https://github.com/vllm-project/vllm",
                        "You serve many users at once from Linux GPU servers, spread one model over several computers, or use AWQ, GPTQ or FP8 models."
                    }
                }
            }
        }
    }
}

#[component]
fn Alternative(name: &'static str, href: String, children: Element) -> Element {
    rsx! {
        div {
            h3 {
                a { class: "tap", href, {name} }
            }
            p { {children} }
        }
    }
}
