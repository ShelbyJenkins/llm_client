use crate::needs::{Answer, Example, Fit, Group, Need};
use dioxus::prelude::*;
use std::collections::BTreeSet;

#[component]
pub fn Compare() -> Element {
    let mut picked = use_signal(BTreeSet::<&'static str>::new);

    let needs: Vec<&'static Need> = Group::ALL
        .iter()
        .flat_map(|group| group.needs)
        .filter(|need| picked.read().contains(need.label))
        .collect();
    let verdicts: [Verdict; 4] = std::array::from_fn(|engine| Verdict::new(&needs, engine));
    let example = Example::ALL.iter().find(|example| {
        example.needs.len() == needs.len()
            && example
                .needs
                .iter()
                .all(|label| picked.read().contains(label))
    });
    let fitting = verdicts
        .iter()
        .filter(|verdict| verdict.misses == 0)
        .count();
    let any = !needs.is_empty();

    rsx! {
        section { id: "compare", class: "white",
            div {
                div { class: "intro",
                    h1 { "What are you building?" }
                    p {
                        "Pick an example, or tick what you need in the tables. You’ll see what still fits, and why."
                    }
                    div { class: "examples",
                        for this in &Example::ALL {
                            button {
                                r#type: "button",
                                class: "choice",
                                aria_pressed: example.is_some_and(|example| example.name == this.name),
                                onclick: move |_| {
                                    let needs: BTreeSet<_> = this.needs.iter().copied().collect();
                                    debug_assert!(
                                        needs
                                            .iter()
                                            .all(|label| {
                                                Group::ALL
                                                    .iter()
                                                    .flat_map(|group| group.needs)
                                                    .any(|need| need.label == *label)
                                            }),
                                        "an example has a need that no table has",
                                    );
                                    picked.set(needs);
                                },
                                {this.name}
                            }
                        }
                    }
                }
                if any {
                    div { id: "results",
                        div { class: "ends",
                            h2 { {example.map_or("What you picked", |example| example.name)} }
                            button {
                                r#type: "button",
                                class: "choice",
                                onclick: move |_| picked.write().clear(),
                                "Clear"
                            }
                        }
                        div { class: "wide",
                            table { role: "table", class: "fits",
                                Heads { verdicts, "What you need" }
                                tbody { role: "rowgroup",
                                    for need in needs.iter().copied() {
                                        tr {
                                            key: "{need.label}",
                                            role: "row",
                                            class: "picked",
                                            th {
                                                role: "rowheader",
                                                scope: "row",
                                                span { class: "need", {need.label} }
                                            }
                                            Answers { need, verdicts }
                                        }
                                    }
                                }
                            }
                        }
                        div { class: "slim",
                            for (engine, verdict) in verdicts.into_iter().enumerate() {
                                div { class: "reasons",
                                    h3 {
                                        {Need::ENGINES[engine]}
                                        " "
                                        span { class: verdict.class(), {verdict.words()} }
                                    }
                                    for (need, answer) in needs
                                        .iter()
                                        .map(|need| (need, need.answers[engine]))
                                        .filter(|(_, answer)| answer.fit == Fit::No || !answer.note.is_empty())
                                    {
                                        p { class: if answer.fit == Fit::No { "misses" },
                                            Mark { fit: answer.fit }
                                            span {
                                                b {
                                                    {need.label}
                                                    ":"
                                                }
                                                " "
                                                {if answer.note.is_empty() { "Not offered" } else { answer.note }}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                p { class: "legend",
                    span {
                        Mark { fit: Fit::Yes }
                        "Ready to use"
                    }
                    span {
                        Mark { fit: Fit::Limits }
                        "With limits or extra work"
                    }
                    span {
                        Mark { fit: Fit::No }
                        "Not offered"
                    }
                }
                for group in &Group::ALL {
                    div { class: "group",
                        h2 { {group.name} }
                        p { class: "quiet", {group.shared} }
                        table { role: "table", class: "fits needs",
                            Heads { verdicts, short: true,
                                span { class: "unseen", "What you need" }
                            }
                            tbody { role: "rowgroup",
                                for need in group.needs {
                                    NeedRow {
                                        key: "{need.label}",
                                        need,
                                        picked,
                                        verdicts,
                                    }
                                }
                            }
                        }
                    }
                }
                div { class: "findings",
                    h2 { "What stands out" }
                    div { class: "halves",
                        p {
                            b { "Against mistral.rs, shipping is easier." }
                            " One build of your program runs on PCs with NVIDIA, AMD, Intel or no graphics card, and lmcpp downloads the engine that fits. AMD and Intel run through Vulkan, untested so far. mistral.rs compiles the engine into your program. For NVIDIA cards that takes the CUDA toolkit, normally a second build, and NVIDIA’s libraries next to your program. "
                            b { "On Windows, mistral.rs 0.9.5 crashes with CUDA" }
                            ", and "
                            a { href: "https://github.com/EricLBuehler/mistral.rs/pull/2583",
                                "the fix"
                            }
                            " isn’t released yet. On Macs and without a graphics card, though, it can be a single executable that downloads nothing, which lmcpp can’t offer."
                        }
                        p {
                            b { "mistral.rs also runs fewer GGUF models." }
                            " lmcpp runs the GGUF models llama.cpp runs, and llama.cpp 1.2.0 names 187 model types in its source, helper models included. mistral.rs 0.9.5 documents 34 for GGUF. It also loads original Hugging Face files and counts more than 45 types in all. Qwen3.5 took it about a month longer than llama.cpp, while DiffusionGemma runs in mistral.rs but not in llama.cpp 1.2.0."
                        }
                        p {
                            b { "Voice is a strength of llama.cpp." }
                            " It speaks with more than a dozen models, Qwen3-TTS and Kokoro among them, and takes audio input with more than 20 model types. mistral.rs speaks with one model, Dia. lmcpp has calls for text to speech and for speech to text."
                        }
                        p {
                            b { "Against vLLM, it’s about who you serve." }
                            " vLLM 0.36.0 is made for GPU servers with many users. It needs Python and about 3.5 GB of packages, doesn’t run natively on Windows, and reads GGUF files only through an experimental plugin. lmcpp puts a model into your own program, on the computer it runs on."
                        }
                        p {
                            b { "Against Ollama, models hardly matter." }
                            " It runs GGUF models on llama.cpp too. What differs is the hardware, the settings you can reach and how much work is left to you."
                        }
                    }
                }
                if any {
                    div { class: "bar", role: "status",
                        for (engine, verdict) in verdicts.into_iter().enumerate() {
                            span { class: "note",
                                b { {Need::ENGINES[engine]} }
                                " "
                                span { class: verdict.class(), {verdict.words()} }
                            }
                        }
                        span { class: "phone",
                            "{fitting} of 4 still "
                            if fitting == 1 {
                                "fits"
                            } else {
                                "fit"
                            }
                        }
                        a { href: "#results", "View results" }
                    }
                }
            }
        }
    }
}

/// How one engine does on everything that is picked.
#[derive(Clone, Copy, PartialEq)]
struct Verdict {
    picked: usize,
    misses: usize,
    limits: usize,
}

impl Verdict {
    fn new(picked: &[&Need], engine: usize) -> Self {
        let count = |fit| {
            picked
                .iter()
                .filter(|need| need.answers[engine].fit == fit)
                .count()
        };
        Self {
            picked: picked.len(),
            misses: count(Fit::No),
            limits: count(Fit::Limits),
        }
    }

    fn words(self) -> String {
        match (self.misses, self.limits, self.picked) {
            (0, 0, _) => "fits".to_owned(),
            (0, _, 1) => "fits, with limits".to_owned(),
            (0, limits, _) => format!("fits, {limits} with limits"),
            (_, _, 1) => "doesn’t fit".to_owned(),
            (misses, _, _) => format!("misses {misses}"),
        }
    }

    fn class(self) -> &'static str {
        if self.misses > 0 { "misses" } else { "fitting" }
    }
}

#[component]
fn Heads(
    verdicts: [Verdict; 4],
    /// Leaves the verdicts out.
    #[props(default)]
    short: bool,
    children: Element,
) -> Element {
    rsx! {
        thead { role: "rowgroup",
            tr { role: "row",
                th { role: "columnheader", scope: "col", {children} }
                for (engine, verdict) in verdicts.into_iter().enumerate() {
                    th {
                        role: "columnheader",
                        scope: "col",
                        class: if engine == 0 { "ours" },
                        class: if verdict.misses > 0 { "out" },
                        {Need::ENGINES[engine]}
                        if !short {
                            span { class: verdict.class(), {verdict.words()} }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn NeedRow(
    need: &'static Need,
    picked: Signal<BTreeSet<&'static str>>,
    verdicts: [Verdict; 4],
) -> Element {
    /// The results above the tables grow. Some browsers don't keep the ticked row in place by
    /// themselves.
    const KEEP_PLACE: &str = r#"
    const label = await dioxus.recv();
    if (!CSS.supports("overflow-anchor", "auto")) {
        const box = document.querySelector(`.need input[value="${label}"]`);
        const top = box.getBoundingClientRect().top;
        new MutationObserver((_, observer) => {
            observer.disconnect();
            scrollBy(0, box.getBoundingClientRect().top - top);
        }).observe(document.getElementById("compare"), { attributes: true, childList: true, subtree: true });
    }
"#;

    let on = picked.read().contains(need.label);

    // A phone has no room for notes in the table, so they stand below the need, one for all
    // engines that share it.
    let mut notes: Vec<&str> = Vec::new();
    for answer in &need.answers {
        if answer.fit != Fit::Yes && !answer.note.is_empty() && !notes.contains(&answer.note) {
            notes.push(answer.note);
        }
    }
    let notes: Vec<String> = notes
        .into_iter()
        .map(|note| {
            let engines: Vec<&str> = Need::ENGINES
                .into_iter()
                .zip(&need.answers)
                .filter(|(_, answer)| answer.note == note)
                .map(|(engine, _)| engine)
                .collect();
            format!("{}: {note}", engines.join(", "))
        })
        .collect();

    rsx! {
        tr { role: "row", class: if on { "picked" },
            th { role: "rowheader", scope: "row",
                label { class: "need",
                    input {
                        r#type: "checkbox",
                        value: need.label,
                        checked: on,
                        onchange: move |event| {
                            let _ = document::eval(KEEP_PLACE).send(need.label);
                            if event.checked() {
                                picked.write().insert(need.label);
                            } else {
                                picked.write().remove(need.label);
                            }
                        },
                    }
                    span {
                        {need.label}
                        span { class: "phone", {notes.join(". ")} }
                    }
                }
            }
            Answers { need, verdicts }
        }
    }
}

#[component]
fn Answers(need: &'static Need, verdicts: [Verdict; 4]) -> Element {
    rsx! {
        for (engine, Answer { fit, note }) in need.answers.into_iter().enumerate() {
            td {
                role: "cell",
                class: if engine == 0 { "ours" },
                class: if verdicts[engine].misses > 0 { "out" },
                class: if fit == Fit::No { "no" },
                span { class: "answer",
                    Mark { fit }
                    span { class: "unseen",
                        match fit {
                            Fit::Yes => "Yes",
                            Fit::Limits => "With limits",
                            Fit::No => "No",
                        }
                    }
                    span { class: "note", {note} }
                }
            }
        }
    }
}

/// A square: full, half full or empty.
#[component]
fn Mark(fit: Fit) -> Element {
    let class = match fit {
        Fit::Yes => "mark full",
        Fit::Limits => "mark half",
        Fit::No => "mark",
    };
    rsx! {
        span { class, aria_hidden: true }
    }
}
