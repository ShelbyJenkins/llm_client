use dioxus::prelude::*;

use crate::page::Code;

#[component]
pub fn Get() -> Element {
    rsx! {
        section { id: "get",
            div {
                div { class: "intro",
                    h1 { "Get lmcpp 0.2" }
                    p {
                        "You need Rust 1.92 or newer, a C compiler and a local GGUF model. On the first run, lmcpp downloads and caches llama-server for your hardware. On Linux and macOS, it uses the system’s tar command to unpack the download."
                    }
                }
                pre { tabindex: 0, "cargo add lmcpp@0.2" }
                p {
                    "Upgrading from 0.1? Read "
                    a { href: "https://docs.rs/lmcpp/0.2.0/lmcpp/#upgrading-from-01", "what to change" }
                    " first. If you already store data with rkyv 0.8, also check the "
                    a { href: "https://docs.rs/lmcpp/0.2.0/lmcpp/#compatibility", "archive format requirements" }
                    "."
                }
                div { class: "actions",
                    a { class: "action", href: "https://docs.rs/lmcpp/0.2.0/lmcpp/", "Read the Rust docs" }
                    a { class: "more", href: "https://crates.io/crates/lmcpp", "View on crates.io" }
                    a { class: "more", href: Code::REPOSITORY, "Source on GitHub" }
                }
                div { class: "intro",
                    h2 { "Run from the command line" }
                    p {
                        "Install both CLI tools, then replace the example path with your model file. Press Ctrl-C to stop the server."
                    }
                }
                pre { tabindex: 0,
                    "cargo install lmcpp --version 0.2.0 --locked\nlmcpp-server-cli -m /path/to/model.gguf"
                }
                div { class: "intro",
                    h2 { "Measure your requests" }
                    p {
                        "Enable "
                        a { href: "https://docs.rs/lmcpp/0.2.0/lmcpp/#recording-requests-locally", "local recording in Rust" }
                        " to see throughput, latency and cache reuse by model. Use "
                        code { "log.report()" }
                        " in your application or read a saved log with the CLI. Keep the log private because it contains local model paths."
                    }
                }
                pre { tabindex: 0, "lmcpp-server-cli report requests.holobase --json" }
            }
        }
    }
}
