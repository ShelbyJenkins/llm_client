use dioxus::prelude::*;

use crate::page::Page;

#[component]
pub fn LlamaServer() -> Element {
    /// What llama-server has, and what lmcpp has instead.
    const LACKS: [(&str, &str); 16] = [
        (
            "Ready-made ROCm, SYCL and OpenVINO builds for AMD and Intel",
            "AMD and Intel cards run through Vulkan, or you supply one of these builds yourself (both untested)",
        ),
        (
            "Ready-made builds for ARM Linux and Windows on ARM",
            "A source build, untested and without the chat page",
        ),
        (
            "Intel Macs, from conda-forge",
            "Not supported, only Apple silicon",
        ),
        (
            "Official Docker images",
            "None, you put your own program in an image",
        ),
        (
            "One model split over several computers, a proof of concept",
            "One computer only",
        ),
        (
            "Model downloads from Hugging Face, Docker Hub or a web address",
            "You give it the path of a file",
        ),
        (
            "Several models behind one address, loaded and unloaded on request",
            "One server per model, started by your program",
        ),
        (
            "A server that keeps running without your program",
            "The server stops when your program ends",
        ),
        (
            "Parallel requests that share one context memory",
            "Each parallel request gets a fixed, equal share",
        ),
        (
            "API keys and HTTPS",
            "Neither. Keep the address on your own computer, or put a proxy in front",
        ),
        (
            "Access for web pages from other addresses",
            "Only pages the server itself delivers",
        ),
        (
            "Live speech over a WebSocket",
            "No Rust call, but your own client can use it over the HTTP address",
        ),
        (
            "Speech that starts playing while it is being made",
            "The finished sound file in one piece",
        ),
        (
            "File and shell tools and local MCP servers for the chat page, experimental",
            "The chat page without them. Your program runs the tools",
        ),
        (
            "A tunnel to reach the server from elsewhere, experimental",
            "Not offered",
        ),
        (
            "A path prefix, your own static files and startup settings for Llama Chat",
            "No startup flags for these. On loopback, the built-in chat page can save settings in ui.json",
        ),
    ];

    rsx! {
        section { id: "work",
            div {
                div { class: "intro",
                    h1 {
                        "“I can start "
                        span { class: "whole", "llama-server" }
                        " myself”"
                    }
                    p {
                        "You can, with "
                        code { "std::process::Command" }
                        ". But a started process isn’t a model that’s ready for your next line of Rust. Here is what lies between the two. The "
                        b { "orange line" }
                        " marks the time the server is running."
                    }
                }
                div { class: "steps",
                    div { class: "heads", aria_hidden: true,
                        div {
                            span {}
                            span { "If you start it yourself" }
                            span { "With lmcpp" }
                        }
                    }
                    Step {
                        name: "Getting the right server",
                        yourself: "You pick the right download for each operating system and graphics card, then ship it or fetch it. With CUDA, NVIDIA’s libraries have to come along.",
                        lmcpp: "lmcpp downloads the official llama.cpp server that fits the computer and keeps it. With an NVIDIA card it also fetches NVIDIA’s libraries if they’re missing. Or you give it the path of a server that you ship.",
                    }
                    Step {
                        name: "Setting it up",
                        yourself: "The settings are strings. A misspelled one doesn’t show until the server starts and quits with an error.",
                        lmcpp: "ServerArgs has typed fields for context size, tool-choice hints and the experimental disk cache for prompts. A misspelled field won’t compile. lmcpp also checks your settings and the model file before it downloads or starts a server.",
                    }
                    Step {
                        name: "Checking the graphics card",
                        yourself: "If no graphics card can be used, llama-server still starts and runs on the CPU. You find out from its log, or because it’s slow.",
                        lmcpp: "If CUDA can’t run on an NVIDIA card, for example because the driver is outdated, lmcpp warns you and tries Vulkan. If that isn’t available either, you get an error that says why. If you ask for CUDA or Vulkan yourself, the start fails unless at least part of the model is on the card. AMD and Intel cards run through Vulkan, untested so far. If Vulkan can’t use a separate graphics card, you get an error too. Without a Vulkan driver, lmcpp warns you and uses the CPU.",
                    }
                    Step {
                        name: "Waiting until it’s ready",
                        running: true,
                        yourself: "A new process says nothing about the model. You ask the server until it stops answering “Loading model”, notice if it quits before that, and decide when to give up.",
                        lmcpp: "You get the server once your model is loaded, along with how much of it is on each GPU. If the server quits or takes too long, the error includes the end of its log.",
                    }
                    Step {
                        name: "Talking to it",
                        running: true,
                        yourself: "You pick a free port or a socket path. Then you write the requests and the streaming, or bring a client that has them.",
                        lmcpp: "There are Rust calls for chat, streaming, several requests at once, embeddings of a whole text or selected parts, reranking, speech to text, text to speech and saved prompts. Completion and embedding requests are checked before they’re sent. All calls go over a private socket, so there’s no port to pick and nothing open to the network unless you ask for it.",
                    }
                    Step {
                        name: "Measuring it",
                        running: true,
                        yourself: "llama-server reports timings with its answers. You collect them, count the failures, and work out speed and latency for each model.",
                        lmcpp: "Turn on the request log, and lmcpp records speed, latency, reused prompt tokens and failures for your Rust calls. You get a report for each model, in your program or on the command line. The log stays on your computer and holds no prompts or answers.",
                    }
                    Step {
                        name: "Stopping it",
                        yourself: "Rust doesn’t stop a child process when its value goes away. You have to stop it on every way out of your program, crashes included, or it keeps running.",
                        lmcpp: "Call server.stop() for each server, then lmcpp::shutdown() once at the end. If your code never gets there, the server still ends with the Rust value. It also ends if your program crashes or is killed, on Linux, macOS and Windows. A later launch cleans up its registration.",
                    }
                }
                p {
                    b { "Do you already have code for all of this?" }
                    " Then you don’t need lmcpp, only a client for "
                    span { class: "whole", "llama-server’s" }
                    " API."
                }
            }
        }
        section { id: "lacks", class: "white",
            div {
                h2 {
                    "What "
                    span { class: "whole", "llama-server" }
                    " has that lmcpp doesn’t"
                }
                p { class: "quiet",
                    "lmcpp runs llama-server for you, so it isn’t a column in the "
                    a { href: Page::Compare.address(), "comparison" }
                    ". These are the parts you give up compared with running it yourself."
                }
                table { class: "pairs",
                    thead {
                        tr {
                            th { scope: "col", "llama-server" }
                            th { scope: "col", class: "ours", "With lmcpp" }
                        }
                    }
                    tbody {
                        for (llama_server, lmcpp) in LACKS {
                            tr {
                                th { scope: "row", {llama_server} }
                                td { {lmcpp} }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn Step(
    name: &'static str,
    #[props(default)] running: bool,
    yourself: &'static str,
    lmcpp: &'static str,
) -> Element {
    rsx! {
        div { class: if running { "running" },
            div {
                h2 { {name} }
                p {
                    span { class: "who", "If you start it yourself" }
                    {yourself}
                }
                p {
                    span { class: "who", "With lmcpp" }
                    {lmcpp}
                }
            }
        }
    }
}
