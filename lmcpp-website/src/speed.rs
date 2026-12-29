use crate::{
    page::Code,
    results::{Engine, Job, Kind, Run, System},
};
use dioxus::prelude::*;
use std::collections::BTreeSet;

#[component]
pub fn Speed() -> Element {
    const DOWNLOAD_AND_RUN: &str =
        "git clone --branch lmcpp-b13368 https://github.com/YOUR-NAME/llm_client
cd llm_client
cargo bench --bench throughput -- /full/path/to/Qwen3-4B-Q4_K_M.gguf";

    let runs = use_hook(Run::all);
    let models: BTreeSet<&String> = runs.iter().map(|run| &run.model).collect();
    let mut find = use_signal(String::new);
    // Empty for all.
    let mut system = use_signal(String::new);
    let mut model = use_signal(String::new);
    let mut sort = use_signal(|| "writing".to_owned());

    let mut shown: Vec<&Run> = runs
        .iter()
        .filter(|run| system.read().is_empty() || run.system.name() == *system.read())
        .filter(|run| model.read().is_empty() || run.model == *model.read())
        .filter(|run| run.matches(&find.read()))
        .collect();
    shown.sort_by_key(|run| run.name.to_lowercase());
    match sort.read().as_str() {
        "writing" => shown.sort_by(|a, b| a.by_speed(b, Job::Writing)),
        "reading" => shown.sort_by(|a, b| a.by_speed(b, Job::Reading)),
        _ => {}
    }
    let lengths: BTreeSet<&String> = runs.iter().map(|run| &run.tokens).collect();
    let tables: Vec<(Kind, &String, Vec<Run>)> = Kind::ALL
        .into_iter()
        .flat_map(|kind| lengths.iter().map(move |tokens| (kind, *tokens)))
        .map(|(kind, tokens)| {
            let runs = shown
                .iter()
                .filter(|run| run.kind == kind && run.tokens == *tokens);
            (kind, tokens, runs.copied().cloned().collect())
        })
        .filter(|(_, _, runs): &(_, _, Vec<Run>)| !runs.is_empty())
        .collect();

    rsx! {
        section { id: "speed",
            div {
                h1 { "Neither engine is faster everywhere" }
                div { class: "halves",
                    p {
                        "We gave lmcpp and mistral.rs the same model on a Linux computer, a Mac and a Windows PC. With two graphics cards, llama.cpp read the prompt about twice as fast and mistral.rs wrote 14% faster. With one of those cards, mistral.rs was about 10% ahead in both. On the processor alone, llama.cpp was ahead in five of six results."
                    }
                    p {
                        "mistral.rs publishes its own benchmark on an NVIDIA GB10, with a different model and a newer build. There it writes 11 to 17% faster than llama.cpp and reads 60 to 69% faster. We haven’t repeated it, so measure with your model on your hardware."
                    }
                }
                div { class: "filters", role: "search",
                    label { class: "field",
                        "Find hardware"
                        input {
                            r#type: "text",
                            value: "{find}",
                            placeholder: "RTX 3090, Vulkan, Ryzen",
                            oninput: move |event| find.set(event.value()),
                        }
                    }
                    label { class: "field",
                        "System"
                        select {
                            value: "{system}",
                            onchange: move |event| system.set(event.value()),
                            option { value: "", "All" }
                            for system in System::of_all(&runs) {
                                option { value: system.name(), {system.name()} }
                            }
                        }
                    }
                    if models.len() > 1 {
                        label { class: "field",
                            "Model"
                            select {
                                value: "{model}",
                                onchange: move |event| model.set(event.value()),
                                option { value: "", "All" }
                                for model in models {
                                    option { value: "{model}", "{model}" }
                                }
                            }
                        }
                    }
                    label { class: "field",
                        "Sort by"
                        select {
                            value: "{sort}",
                            onchange: move |event| sort.set(event.value()),
                            option { value: "writing", "Fastest writing" }
                            option { value: "reading", "Fastest reading" }
                            option { value: "name", "Name" }
                        }
                    }
                }
                if tables.is_empty() {
                    div { class: "nothing", role: "status",
                        p {
                            "Nothing matches. If your hardware is missing, you could be the first to measure it, see below."
                        }
                        button {
                            r#type: "button",
                            class: "choice",
                            onclick: move |_| {
                                find.set(String::new());
                                system.set(String::new());
                                model.set(String::new());
                            },
                            "Clear filters"
                        }
                    }
                }
                for (kind, tokens, runs) in tables {
                    Results { kind, tokens: tokens.clone(), runs }
                }
                p { class: "quiet",
                    "Marked numbers lead by 10% or more. Smaller differences mean little. The texts are shorter in the processor test, so don’t compare the two tables with each other. With several cards, llama.cpp splits the model by layer and mistral.rs splits every layer. The NVIDIA cards were measured with CUDA and again with Vulkan. With Vulkan they read 18 to 35% slower and wrote 5 to 14% slower. We have no results from AMD or Intel cards yet."
                }
                p { class: "vllm",
                    b { "We haven’t measured vLLM." }
                    " In "
                    a { href: "https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp/",
                        "a published test from October 2026"
                    }
                    " with a 27B model, it was 10 to 12% faster than llama.cpp for one request. With 32 requests at once, the two were level on an RTX 4090, and vLLM was 2.3 to 2.5 times as fast on two cards with more memory."
                }
            }
        }
        section { id: "add", class: "white",
            div {
                h2 { "Add your computer" }
                ol {
                    li {
                        "Download "
                        a { href: "https://huggingface.co/ggml-org/spec-for-testing-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf",
                            "Qwen3-4B-Q4_K_M.gguf"
                        }
                        " (2.5 GB), the file behind every result so far."
                    }
                    li {
                        "Fork "
                        a { href: Code::REPOSITORY, "the repository" }
                        ", close other programs and run the benchmark in your copy. It measures the processor, one graphics card and all of them together."
                    }
                    li {
                        "It adds your rows to "
                        a { href: Code::RESULTS, "RESULTS.md" }
                        ". Commit that file and open a pull request."
                    }
                }
                pre { tabindex: 0, {DOWNLOAD_AND_RUN} }
                p {
                    "To measure mistral.rs as well, put "
                    code { "--mistralrs /full/path/to/mistralrs" }
                    " before the model. Graphics cards are measured through Metal on Macs, CUDA on NVIDIA and Vulkan on AMD and Intel. With Vulkan, mistral.rs is left out. Computers without a graphics card add only a processor row."
                }
                p { class: "quiet",
                    "A row names your operating system, processor, memory, graphics cards and the model file. It doesn’t contain your name or folders."
                }
            }
        }
    }
}

#[component]
fn Results(kind: Kind, tokens: String, runs: Vec<Run>) -> Element {
    /// In the order of the columns.
    const JOBS: [(&str, Job); 2] = [("Reading", Job::Reading), ("Writing", Job::Writing)];

    let tokens = tokens
        .replace("4000", "4,000")
        .replace("1000", "1,000")
        .replace(" in,", " tokens in and");

    rsx! {
        div { class: "group",
            h2 { {kind.name()} }
            p { class: "quiet", "One request after a short warm-up, {tokens}." }
            div {
                class: "wide scrolls",
                tabindex: 0,
                role: "region",
                aria_label: kind.name(),
                table { class: "speeds",
                    thead {
                        tr {
                            th { scope: "col", "Tokens per second" }
                            th { scope: "col", "Model" }
                            th { scope: "col", "Reading, lmcpp" }
                            th { scope: "col", "Reading, mistral.rs" }
                            th { scope: "col", "Writing, lmcpp" }
                            th { scope: "col", "Writing, mistral.rs" }
                        }
                    }
                    tbody {
                        for run in &runs {
                            tr {
                                th { scope: "row",
                                    {run.name.as_str()}
                                    span { {run.about.as_str()} }
                                }
                                td {
                                    span { class: "model", {run.model.as_str()} }
                                }
                                for (_, job) in JOBS {
                                    TokensPerSecond {
                                        run: run.clone(),
                                        engine: Engine::Lmcpp,
                                        job,
                                    }
                                    TokensPerSecond {
                                        run: run.clone(),
                                        engine: Engine::MistralRs,
                                        job,
                                    }
                                }
                            }
                            if run.unreleased {
                                tr {
                                    td { colspan: 6,
                                        p { class: "warning",
                                            b { "RTX 4080 with CUDA:" }
                                            " "
                                            Unreleased {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "slim",
                for run in &runs {
                    div {
                        h3 { {run.name.as_str()} }
                        p { class: "about", "{run.model}, {run.about}" }
                        table { class: "speeds",
                            thead {
                                tr {
                                    th { scope: "col", "Tokens/s" }
                                    th { scope: "col", "lmcpp" }
                                    th { scope: "col", "mistral.rs" }
                                }
                            }
                            tbody {
                                for (name, job) in JOBS {
                                    tr {
                                        th { scope: "row", {name} }
                                        TokensPerSecond {
                                            run: run.clone(),
                                            engine: Engine::Lmcpp,
                                            job,
                                        }
                                        TokensPerSecond {
                                            run: run.clone(),
                                            engine: Engine::MistralRs,
                                            job,
                                        }
                                    }
                                }
                            }
                        }
                        if run.unreleased {
                            p { class: "warning", Unreleased {} }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn TokensPerSecond(run: Run, engine: Engine, job: Job) -> Element {
    let measured = run.speeds[engine as usize];
    let class = match measured.speed(job) {
        Some(_) if run.leads(engine, job) => "leads",
        Some(_) => "",
        None => "none",
    };
    rsx! {
        td {
            span { class, {measured.words(job)} }
        }
    }
}

/// Why the one result with an unreleased mistral.rs says little about the hardware.
#[component]
fn Unreleased() -> Element {
    rsx! {
        b { "This shows mistral.rs on Windows, not the RTX 4080 in general." }
        " On Windows, mistral.rs lacks paged attention and the CUDA graphs that depend on it, which probably explains the slow writing. On Linux, it has both and wrote faster than lmcpp on an RTX 3090. mistral.rs 0.9.5 contains a bug that is reported to crash CUDA on Windows, so we used an unreleased build with "
        a { href: "https://github.com/EricLBuehler/mistral.rs/pull/2583", "a proposed fix" }
        " and a changed copy of our benchmark. The result isn’t in RESULTS.md."
    }
}
