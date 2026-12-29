use dioxus::prelude::*;

use crate::page::Page;

#[component]
pub fn Overview() -> Element {
    let tag = crate::page::Code::LLAMA_CPP_TAG;
    rsx! {
        section { id: "top",
            div {
                div { class: "halves",
                    div { class: "pitch",
                        h1 { "Run llama.cpp from Rust" }
                        p {
                            "Give lmcpp a local GGUF model. It selects a backend for your hardware, downloads and starts llama-server, then gives your Rust program a handle for requests."
                        }
                        div { class: "actions",
                            a { class: "action", href: Page::Get.address(), "Get lmcpp" }
                            a {
                                class: "more",
                                href: Page::LlamaServer.address(),
                                "Can’t I just start llama-server myself?"
                            }
                        }
                        Hardware {}
                    }
                    Code {}
                }
                div { class: "uses",
                    h2 { "What your app can use it for" }
                    ul {
                        Use { name: "Text", models: "Llama, Qwen and Gemma",
                            "Completions, chat, tool calls and JSON that follows your schema, whole or streamed."
                        }
                        Use {
                            name: "Images as input",
                            models: "58 vision projector types",
                            "Ask about photos, read documents and scans."
                        }
                        Use {
                            name: "Audio as input",
                            models: "Over 20 audio projector types",
                            "Turn speech into text, or ask about a recording."
                        }
                        Use {
                            name: "Speech as output",
                            models: "13 text-to-speech models",
                            "Turn text into spoken audio."
                        }
                        Use {
                            name: "Embeddings and reranking",
                            models: "EmbeddingGemma and BGE",
                            "Embed selected parts of a document, search by meaning and rerank the results."
                        }
                        Use { name: "Decisions", models: "18 decision model types",
                            "Choose, score or answer yes or no. LFM3-D1 can also locate objects in images."
                        }
                    }
                    p { class: "quiet",
                        "llama.cpp {tag} lists 191 GGUF architecture names, including aliases and helper models. Supported tasks depend on the model. For images or audio, use the matching projector file (mmproj) to turn the input into embeddings."
                    }
                }
            }
        }
        section { id: "ship", class: "white",
            div {
                div { class: "intro",
                    h2 { "Ship it like any other app" }
                    p {
                        "You build your program once per operating system. When it starts on someone’s computer, lmcpp looks at the hardware and downloads the llama.cpp server that fits. Here is what that saves you compared with building mistral.rs into your program."
                    }
                }
                Sides {
                    label: "Building and shipping compared",
                    topic: "Step",
                    first: rsx! {
                        span { class: "ours", "lmcpp" }
                    },
                    second: "mistral.rs",
                    Row {
                        name: "What you install to build",
                        first: "Rust, and a C compiler for some of lmcpp’s dependencies. llama.cpp is downloaded ready-made, and your users need neither",
                        second: "Rust and a C compiler, plus NVIDIA’s CUDA toolkit to support NVIDIA cards",
                    }
                    Row {
                        name: "Builds for Windows PCs",
                        first: "One x64 build supports CPU, CUDA and Vulkan. We haven’t tested Vulkan on AMD or Intel cards yet",
                        second: "Normally two, because you choose the hardware when you compile",
                    }
                    Row {
                        name: "What you ship",
                        first: "Your program",
                        second: "Your program with the engine inside, and with CUDA also NVIDIA’s libraries",
                    }
                    Row {
                        name: "What NVIDIA users install",
                        first: "Only a recent driver. lmcpp downloads NVIDIA’s libraries if they’re missing",
                        second: "Only a recent driver, if you ship the libraries",
                    }
                    Row {
                        name: "First start",
                        first: "Downloads the server and, if needed, the CUDA libraries. Download size depends on the platform and backend",
                        second: "No engine to download",
                    }
                    Row {
                        name: "Without internet",
                        first: "Put the server in your installer and tell lmcpp where it is. You then choose the right one yourself",
                        second: "Works as it is",
                    }
                    Row {
                        name: "The model",
                        first: "You ship or download the file yourself",
                        second: "Downloaded from Hugging Face, or shipped with your program",
                    }
                }
                p {
                    a { class: "tap", href: Page::Compare.address(),
                        "Compare the other options too"
                    }
                }
            }
        }
        section { id: "where",
            div {
                div { class: "intro",
                    h2 { "How your program talks to the engine" }
                    p {
                        "lmcpp runs llama-server as a separate process and talks to it over a private socket. If the engine crashes, your call returns an error and your program keeps running."
                    }
                }
                Sides {
                    label: "How each option connects",
                    topic: "Option",
                    first: rsx! { "How you connect" },
                    second: "Who starts and stops it",
                    Row {
                        name: "lmcpp",
                        ours: true,
                        first: "A private Unix socket, on Windows too. There’s no port to pick, and nothing is open to the network. You can open an HTTP port as well",
                        second: "lmcpp does, from your program",
                    }
                    Row {
                        name: "llama-server yourself",
                        first: "HTTP on a local port, or a Unix socket if you set one up",
                        second: "You do",
                    }
                    Row {
                        name: "Ollama",
                        first: "HTTP on a local port, 11434 by default, which every program on the computer can use",
                        second: "Ollama does. It runs in the background, apart from your program",
                    }
                    Row {
                        name: "mistral.rs",
                        first: "Rust function calls, because the engine is compiled into your program",
                        second: "Nobody has to, there’s no second process. But a hard crash in the engine ends your program too",
                    }
                }
            }
        }
    }
}

#[component]
fn Hardware() -> Element {
    rsx! {
        div { class: "hardware",
            ul { aria_label: "Operating systems",
                for logo in [Logo::Windows, Logo::MacOs, Logo::Linux] {
                    li { class: "logo-name",
                        Drawing { logo }
                        {logo.name()}
                    }
                }
            }
            ul { aria_label: "Graphics cards",
                for (logo, id, tip) in [
                    (
                        Logo::Nvidia,
                        "tip-nvidia",
                        "Runs on CUDA. If CUDA can’t run, lmcpp tries Vulkan.",
                    ),
                    (Logo::Amd, "tip-amd", "Runs on Vulkan. Not tested on AMD cards yet."),
                    (Logo::Intel, "tip-intel", "Runs on Vulkan. Not tested on Intel cards yet."),
                ]
                {
                    li {
                        button {
                            r#type: "button",
                            class: "logo-name",
                            aria_describedby: id,
                            Drawing { logo }
                            {logo.name()}
                        }
                        span { role: "tooltip", id, {tip} }
                    }
                }
            }
        }
    }
}

#[component]
fn Drawing(logo: Logo) -> Element {
    // The logos of AMD and Intel are wide and leave the top and bottom of the square empty.
    let (view_box, width) = match logo {
        Logo::Amd | Logo::Intel => ("0 6 24 12", 48),
        Logo::Windows | Logo::MacOs | Logo::Linux | Logo::Nvidia => ("0 0 24 24", 28),
    };
    rsx! {
        svg {
            "aria-hidden": "true",
            view_box,
            width,
            height: 28,
            fill: "currentColor",
            path { d: logo.outline() }
        }
    }
}

/// From Simple Icons 11.0.0, CC0.
#[derive(Clone, Copy, PartialEq)]
enum Logo {
    Windows,
    MacOs,
    Linux,
    Nvidia,
    Amd,
    Intel,
}

impl Logo {
    fn name(self) -> &'static str {
        match self {
            Self::Windows => "Windows",
            Self::MacOs => "macOS",
            Self::Linux => "Linux",
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
        }
    }

    fn outline(self) -> &'static str {
        match self {
            Self::Windows => {
                "M0,0H11.377V11.372H0ZM12.623,0H24V11.372H12.623ZM0,12.623H11.377V24H0Zm12.623,0H24V24H12.623"
            }
            Self::MacOs => {
                "M12.152 6.896c-.948 0-2.415-1.078-3.96-1.04-2.04.027-3.91 1.183-4.961 3.014-2.117 3.675-.546 9.103 1.519 12.09 1.013 1.454 2.208 3.09 3.792 3.039 1.52-.065 2.09-.987 3.935-.987 1.831 0 2.35.987 3.96.948 1.637-.026 2.676-1.48 3.676-2.948 1.156-1.688 1.636-3.325 1.662-3.415-.039-.013-3.182-1.221-3.22-4.857-.026-3.04 2.48-4.494 2.597-4.559-1.429-2.09-3.623-2.324-4.39-2.376-2-.156-3.675 1.09-4.61 1.09zM15.53 3.83c.843-1.012 1.4-2.427 1.245-3.83-1.207.052-2.662.805-3.532 1.818-.78.896-1.454 2.338-1.273 3.714 1.338.104 2.715-.688 3.559-1.701"
            }
            Self::Linux => {
                "M12.504 0c-.155 0-.315.008-.48.021-4.226.333-3.105 4.807-3.17 6.298-.076 1.092-.3 1.953-1.05 3.02-.885 1.051-2.127 2.75-2.716 4.521-.278.832-.41 1.684-.287 2.489a.424.424 0 00-.11.135c-.26.268-.45.6-.663.839-.199.199-.485.267-.797.4-.313.136-.658.269-.864.68-.09.189-.136.394-.132.602 0 .199.027.4.055.536.058.399.116.728.04.97-.249.68-.28 1.145-.106 1.484.174.334.535.47.94.601.81.2 1.91.135 2.774.6.926.466 1.866.67 2.616.47.526-.116.97-.464 1.208-.946.587-.003 1.23-.269 2.26-.334.699-.058 1.574.267 2.577.2.025.134.063.198.114.333l.003.003c.391.778 1.113 1.132 1.884 1.071.771-.06 1.592-.536 2.257-1.306.631-.765 1.683-1.084 2.378-1.503.348-.199.629-.469.649-.853.023-.4-.2-.811-.714-1.376v-.097l-.003-.003c-.17-.2-.25-.535-.338-.926-.085-.401-.182-.786-.492-1.046h-.003c-.059-.054-.123-.067-.188-.135a.357.357 0 00-.19-.064c.431-1.278.264-2.55-.173-3.694-.533-1.41-1.465-2.638-2.175-3.483-.796-1.005-1.576-1.957-1.56-3.368.026-2.152.236-6.133-3.544-6.139zm.529 3.405h.013c.213 0 .396.062.584.198.19.135.33.332.438.533.105.259.158.459.166.724 0-.02.006-.04.006-.06v.105a.086.086 0 01-.004-.021l-.004-.024a1.807 1.807 0 01-.15.706.953.953 0 01-.213.335.71.71 0 00-.088-.042c-.104-.045-.198-.064-.284-.133a1.312 1.312 0 00-.22-.066c.05-.06.146-.133.183-.198.053-.128.082-.264.088-.402v-.02a1.21 1.21 0 00-.061-.4c-.045-.134-.101-.2-.183-.333-.084-.066-.167-.132-.267-.132h-.016c-.093 0-.176.03-.262.132a.8.8 0 00-.205.334 1.18 1.18 0 00-.09.4v.019c.002.089.008.179.02.267-.193-.067-.438-.135-.607-.202a1.635 1.635 0 01-.018-.2v-.02a1.772 1.772 0 01.15-.768c.082-.22.232-.406.43-.533a.985.985 0 01.594-.2zm-2.962.059h.036c.142 0 .27.048.399.135.146.129.264.288.344.465.09.199.14.4.153.667v.004c.007.134.006.2-.002.266v.08c-.03.007-.056.018-.083.024-.152.055-.274.135-.393.2.012-.09.013-.18.003-.267v-.015c-.012-.133-.04-.2-.082-.333a.613.613 0 00-.166-.267.248.248 0 00-.183-.064h-.021c-.071.006-.13.04-.186.132a.552.552 0 00-.12.27.944.944 0 00-.023.33v.015c.012.135.037.2.08.334.046.134.098.2.166.268.01.009.02.018.034.024-.07.057-.117.07-.176.136a.304.304 0 01-.131.068 2.62 2.62 0 01-.275-.402 1.772 1.772 0 01-.155-.667 1.759 1.759 0 01.08-.668 1.43 1.43 0 01.283-.535c.128-.133.26-.2.418-.2zm1.37 1.706c.332 0 .733.065 1.216.399.293.2.523.269 1.052.468h.003c.255.136.405.266.478.399v-.131a.571.571 0 01.016.47c-.123.31-.516.643-1.063.842v.002c-.268.135-.501.333-.775.465-.276.135-.588.292-1.012.267a1.139 1.139 0 01-.448-.067 3.566 3.566 0 01-.322-.198c-.195-.135-.363-.332-.612-.465v-.005h-.005c-.4-.246-.616-.512-.686-.71-.07-.268-.005-.47.193-.6.224-.135.38-.271.483-.336.104-.074.143-.102.176-.131h.002v-.003c.169-.202.436-.47.839-.601.139-.036.294-.065.466-.065zm2.8 2.142c.358 1.417 1.196 3.475 1.735 4.473.286.534.855 1.659 1.102 3.024.156-.005.33.018.513.064.646-1.671-.546-3.467-1.089-3.966-.22-.2-.232-.335-.123-.335.59.534 1.365 1.572 1.646 2.757.13.535.16 1.104.021 1.67.067.028.135.06.205.067 1.032.534 1.413.938 1.23 1.537v-.043c-.06-.003-.12 0-.18 0h-.016c.151-.467-.182-.825-1.065-1.224-.915-.4-1.646-.336-1.77.465-.008.043-.013.066-.018.135-.068.023-.139.053-.209.064-.43.268-.662.669-.793 1.187-.13.533-.17 1.156-.205 1.869v.003c-.02.334-.17.838-.319 1.35-1.5 1.072-3.58 1.538-5.348.334a2.645 2.645 0 00-.402-.533 1.45 1.45 0 00-.275-.333c.182 0 .338-.03.465-.067a.615.615 0 00.314-.334c.108-.267 0-.697-.345-1.163-.345-.467-.931-.995-1.788-1.521-.63-.4-.986-.87-1.15-1.396-.165-.534-.143-1.085-.015-1.645.245-1.07.873-2.11 1.274-2.763.107-.065.037.135-.408.974-.396.751-1.14 2.497-.122 3.854a8.123 8.123 0 01.647-2.876c.564-1.278 1.743-3.504 1.836-5.268.048.036.217.135.289.202.218.133.38.333.59.465.21.201.477.335.876.335.039.003.075.006.11.006.412 0 .73-.134.997-.268.29-.134.52-.334.74-.4h.005c.467-.135.835-.402 1.044-.7zm2.185 8.958c.037.6.343 1.245.882 1.377.588.134 1.434-.333 1.791-.765l.211-.01c.315-.007.577.01.847.268l.003.003c.208.199.305.53.391.876.085.4.154.78.409 1.066.486.527.645.906.636 1.14l.003-.007v.018l-.003-.012c-.015.262-.185.396-.498.595-.63.401-1.746.712-2.457 1.57-.618.737-1.37 1.14-2.036 1.191-.664.053-1.237-.2-1.574-.898l-.005-.003c-.21-.4-.12-1.025.056-1.69.176-.668.428-1.344.463-1.897.037-.714.076-1.335.195-1.814.12-.465.308-.797.641-.984l.045-.022zm-10.814.049h.01c.053 0 .105.005.157.014.376.055.706.333 1.023.752l.91 1.664.003.003c.243.533.754 1.064 1.189 1.637.434.598.77 1.131.729 1.57v.006c-.057.744-.48 1.148-1.125 1.294-.645.135-1.52.002-2.395-.464-.968-.536-2.118-.469-2.857-.602-.369-.066-.61-.2-.723-.4-.11-.2-.113-.602.123-1.23v-.004l.002-.003c.117-.334.03-.752-.027-1.118-.055-.401-.083-.71.043-.94.16-.334.396-.4.69-.533.294-.135.64-.202.915-.47h.002v-.002c.256-.268.445-.601.668-.838.19-.201.38-.336.663-.336zm7.159-9.074c-.435.201-.945.535-1.488.535-.542 0-.97-.267-1.28-.466-.154-.134-.28-.268-.373-.335-.164-.134-.144-.333-.074-.333.109.016.129.134.199.2.096.066.215.2.36.333.292.2.68.467 1.167.467.485 0 1.053-.267 1.398-.466.195-.135.445-.334.648-.467.156-.136.149-.267.279-.267.128.016.034.134-.147.332a8.097 8.097 0 01-.69.468zm-1.082-1.583V5.64c-.006-.02.013-.042.029-.05.074-.043.18-.027.26.004.063 0 .16.067.15.135-.006.049-.085.066-.135.066-.055 0-.092-.043-.141-.068-.052-.018-.146-.008-.163-.065zm-.551 0c-.02.058-.113.049-.166.066-.047.025-.086.068-.14.068-.05 0-.13-.02-.136-.068-.01-.066.088-.133.15-.133.08-.031.184-.047.259-.005.019.009.036.03.03.05v.02h.003z"
            }
            Self::Nvidia => {
                "M8.948 8.798v-1.43a6.7 6.7 0 0 1 .424-.018c3.922-.124 6.493 3.374 6.493 3.374s-2.774 3.851-5.75 3.851c-.398 0-.787-.062-1.158-.185v-4.346c1.528.185 1.837.857 2.747 2.385l2.04-1.714s-1.492-1.952-4-1.952a6.016 6.016 0 0 0-.796.035m0-4.735v2.138l.424-.027c5.45-.185 9.01 4.47 9.01 4.47s-4.08 4.964-8.33 4.964c-.37 0-.733-.035-1.095-.097v1.325c.3.035.61.062.91.062 3.957 0 6.82-2.023 9.593-4.408.459.371 2.34 1.263 2.73 1.652-2.633 2.208-8.772 3.984-12.253 3.984-.335 0-.653-.018-.971-.053v1.864H24V4.063zm0 10.326v1.131c-3.657-.654-4.673-4.46-4.673-4.46s1.758-1.944 4.673-2.262v1.237H8.94c-1.528-.186-2.73 1.245-2.73 1.245s.68 2.412 2.739 3.11M2.456 10.9s2.164-3.197 6.5-3.533V6.201C4.153 6.59 0 10.653 0 10.653s2.35 6.802 8.948 7.42v-1.237c-4.84-.6-6.492-5.936-6.492-5.936z"
            }
            Self::Amd => {
                "M18.324 9.137l1.559 1.56h2.556v2.557L24 14.814V9.137zM2 9.52l-2 4.96h1.309l.37-.982H3.9l.408.982h1.338L3.432 9.52zm4.209 0v4.955h1.238v-3.092l1.338 1.562h.188l1.338-1.556v3.091h1.238V9.52H10.47l-1.592 1.845L7.287 9.52zm6.283 0v4.96h2.057c1.979 0 2.88-1.046 2.88-2.472 0-1.36-.937-2.488-2.747-2.488zm1.237.91h.792c1.17 0 1.63.711 1.63 1.57 0 .728-.372 1.572-1.616 1.572h-.806zm-10.985.273l.791 1.932H2.008zm17.137.307l-1.604 1.603v2.25h2.246l1.604-1.607h-2.246z"
            }
            Self::Intel => {
                "M20.42 7.345v9.18h1.651v-9.18zM0 7.475v1.737h1.737V7.474zm9.78.352v6.053c0 .513.044.945.13 1.292.087.34.235.618.44.828.203.21.475.359.803.451.334.093.754.136 1.255.136h.216v-1.533c-.24 0-.445-.012-.593-.037a.672.672 0 0 1-.39-.173.693.693 0 0 1-.173-.377 4.002 4.002 0 0 1-.037-.606v-2.182h1.193v-1.416h-1.193V7.827zm-3.505 2.312c-.396 0-.76.08-1.082.241-.327.161-.6.384-.822.668l-.087.117v-.902H2.658v6.256h1.639v-3.214c.018-.588.16-1.02.433-1.299.29-.297.642-.445 1.044-.445.476 0 .841.149 1.082.433.235.284.359.686.359 1.2v3.324h1.663V12.97c.006-.89-.229-1.595-.686-2.09-.458-.495-1.1-.742-1.917-.742zm10.065.006a3.252 3.252 0 0 0-2.306.946c-.29.29-.525.637-.692 1.033a3.145 3.145 0 0 0-.254 1.273c0 .452.08.878.241 1.274.161.395.39.742.674 1.032.284.29.637.526 1.045.693.408.173.86.26 1.342.26 1.397 0 2.262-.637 2.782-1.23l-1.187-.904c-.248.297-.841.699-1.583.699-.464 0-.847-.105-1.138-.321a1.588 1.588 0 0 1-.593-.872l-.019-.056h4.915v-.587c0-.451-.08-.872-.235-1.267a3.393 3.393 0 0 0-.661-1.033 3.013 3.013 0 0 0-1.02-.692 3.345 3.345 0 0 0-1.311-.248zm-16.297.118v6.256h1.651v-6.256zm16.278 1.286c1.132 0 1.664.797 1.664 1.255l-3.32.006c0-.458.525-1.255 1.656-1.261zm7.073 3.814a.606.606 0 0 0-.606.606.606.606 0 0 0 .606.606.606.606 0 0 0 .606-.606.606.606 0 0 0-.606-.606zm-.008.105a.5.5 0 0 1 .002 0 .5.5 0 0 1 .5.501.5.5 0 0 1-.5.5.5.5 0 0 1-.5-.5.5.5 0 0 1 .498-.5zm-.233.155v.699h.13v-.285h.093l.173.285h.136l-.18-.297a.191.191 0 0 0 .118-.056c.03-.03.05-.074.05-.136 0-.068-.02-.117-.063-.154-.037-.038-.105-.056-.185-.056zm.13.099h.154c.019 0 .037.006.056.012a.064.064 0 0 1 .037.031c.013.013.012.031.012.056a.124.124 0 0 1-.012.055.164.164 0 0 1-.037.031c-.019.006-.037.013-.056.013h-.154Z"
            }
        }
    }
}

#[component]
fn Code() -> Element {
    rsx! {
        div { class: "code",
            div { tabindex: 0, role: "region", aria_label: "Code sample",
                div { class: "lines",
                    div { class: "program", aria_hidden: true }
                    div { class: "server", aria_hidden: true }
                    pre {
                        b { "use" }
                        " lmcpp::*;\n\n"
                        b { "fn" }
                        " main() -> LmcppResult<()> {{\n    run().and(lmcpp::shutdown())\n}}\n\n"
                        b { "fn" }
                        " run() -> LmcppResult<()> {{\n    "
                        b { "let" }
                        " args = ServerArgs::builder()\n        .model("
                        i { "\"/path/to/model.gguf\"" }
                        ")?\n        .build();\n    "
                        b { "let" }
                        " server = LmcppServerLauncher::builder()\n        .server_args(args)\n        .load()?;\n\n    "
                        b { "let" }
                        " reply = server.completion(\n        CompletionRequest::builder()\n            .prompt("
                        i { "\"Three facts about Rust:\\n1.\"" }
                        ")\n            .n_predict(64),\n    );\n    "
                        b { "let" }
                        " stopped = server.stop();\n\n    "
                        b { "if let" }
                        " Some(text) = reply?.content {{\n        println!("
                        i { "\"{{text}}\"" }
                        ");\n    }}\n    stopped\n}}"
                    }
                }
            }
            p {
                span { class: "program", "your program is running" }
                span { class: "server", "the server is running" }
            }
        }
    }
}

#[component]
fn Use(name: &'static str, models: &'static str, children: Element) -> Element {
    rsx! {
        li {
            h3 { {name} }
            p { class: "models", {models} }
            p { {children} }
        }
    }
}

/// A table with two sides. The roles keep it a table for screen readers when a phone stacks it.
#[component]
fn Sides(
    label: &'static str,
    topic: &'static str,
    first: Element,
    second: &'static str,
    children: Element,
) -> Element {
    rsx! {
        div {
            class: "scrolls",
            tabindex: 0,
            role: "region",
            aria_label: label,
            table { role: "table", class: "sides",
                thead { role: "rowgroup",
                    tr { role: "row",
                        th { role: "columnheader", scope: "col",
                            span { class: "unseen", {topic} }
                        }
                        th { role: "columnheader", scope: "col", {first} }
                        th { role: "columnheader", scope: "col", {second} }
                    }
                }
                tbody { role: "rowgroup", {children} }
            }
        }
    }
}

#[component]
fn Row(
    name: &'static str,
    #[props(default)] ours: bool,
    first: &'static str,
    second: &'static str,
) -> Element {
    rsx! {
        tr { role: "row",
            th { role: "rowheader", scope: "row", class: if ours { "ours" }, {name} }
            td { role: "cell", {first} }
            td { role: "cell", {second} }
        }
    }
}
