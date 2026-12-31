use dioxus::prelude::*;

use crate::{
    alternatives::Alternatives, compare::Compare, get::Get, llama_server::LlamaServer,
    missing::Missing, overview::Overview, speed::Speed,
};

// In the head of `index.html`, so that no page ever shows without it.
const _: Asset = asset!(
    "/assets/main.css",
    AssetOptions::css().with_static_head(true)
);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Page {
    Overview,
    Compare,
    LlamaServer,
    Speed,
    Alternatives,
    Get,
    Missing,
}

impl Page {
    pub const IN_MENU: [Self; 6] = [
        Self::Overview,
        Self::Compare,
        Self::LlamaServer,
        Self::Speed,
        Self::Alternatives,
        Self::Get,
    ];
    /// The folder has the name in `base_path` in `Dioxus.toml`.
    const ROOT: &str = "/llm_client/";

    /// Its folder in the website.
    pub fn folder(self) -> &'static str {
        match self {
            Self::Overview | Self::Missing => "",
            Self::Compare => "compare/",
            Self::LlamaServer => "llama-server/",
            Self::Speed => "speed/",
            Self::Alternatives => "alternatives/",
            Self::Get => "get/",
        }
    }

    pub fn address(self) -> String {
        format!("{}{}", Self::ROOT, self.folder())
    }

    fn name_in_menu(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Compare => "Compare",
            Self::LlamaServer => "llama-server",
            Self::Speed => "Speed",
            Self::Alternatives => "Alternatives",
            Self::Get => "Get lmcpp",
            Self::Missing => unreachable!("not in the menu"),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn at(route: &str) -> Self {
        let folder = route.trim_matches('/');
        Self::IN_MENU
            .into_iter()
            .find(|page| page.folder().trim_matches('/') == folder)
            .unwrap_or(Self::Missing)
    }
}

/// The page at the browser's address, in place of the written one.
#[cfg(target_arch = "wasm32")]
#[component]
pub fn InBrowser() -> Element {
    // Only now, below the same page: if it went first, the browser would lose its place. What
    // the visitor has ticked, typed or focused by then passes to its twin.
    const TAKE_OVER: &str = r#"
    const written = document.getElementById("written");
    const controls = (part) => [...part.querySelectorAll("a, button, input, select, [tabindex]")];
    const old = controls(written);
    const focused = old.indexOf(document.activeElement);
    written.remove();
    const twins = controls(document);
    twins[focused]?.focus({ preventScroll: true });
    old.forEach((control, i) => {
        const twin = twins[i];
        if (control.type === "checkbox") {
            if (control.checked !== twin.checked) twin.click();
        } else if (control.matches("input, select") && control.value !== twin.value) {
            twin.value = control.value;
            twin.dispatchEvent(new Event("input", { bubbles: true }));
            twin.dispatchEvent(new Event("change", { bubbles: true }));
        }
    });
"#;

    let page = use_hook(|| Page::at(&history().current_route()));
    use_effect(|| {
        document::eval(TAKE_OVER);
    });
    rsx! {
        Layout { page }
    }
}

#[component]
pub fn Layout(page: Page) -> Element {
    let tag = Code::LLAMA_CPP_TAG;
    rsx! {
        header {
            div {
                a { class: "logo", href: Page::Overview.address(), "lmcpp" }
                nav { aria_label: "Pages",
                    for other in Page::IN_MENU {
                        a {
                            href: other.address(),
                            aria_current: (other == page).then_some("page"),
                            {other.name_in_menu()}
                        }
                    }
                    a {
                        class: "github",
                        href: Code::REPOSITORY,
                        aria_label: "lmcpp on GitHub",
                        svg {
                            "aria-hidden": "true",
                            view_box: "0 0 24 24",
                            width: 22,
                            height: 22,
                            fill: "currentColor",
                            // From Simple Icons 11.0.0, CC0.
                            path { d: "M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" }
                        }
                    }
                }
            }
        }
        main {
            match page {
                Page::Overview => rsx! {
                    Overview {}
                },
                Page::Compare => rsx! {
                    Compare {}
                },
                Page::LlamaServer => rsx! {
                    LlamaServer {}
                },
                Page::Speed => rsx! {
                    Speed {}
                },
                Page::Alternatives => rsx! {
                    Alternatives {}
                },
                Page::Get => rsx! {
                    Get {}
                },
                Page::Missing => rsx! {
                    Missing {}
                },
            }
        }
        footer {
            div {
                p {
                    "lmcpp is MIT licensed. The default server in lmcpp 0.2 is the llama.cpp nightly build {tag}."
                }
                p { class: "sources",
                    a { href: Code::RESULTS, "our speed results" }
                    a { href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/src/llama-arch.cpp",
                        "GGUF architecture names"
                    }
                    a { href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/tools/server/README.md",
                        "llama-server’s documentation"
                    }
                    a { href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/tools/mtmd/mtmd.cpp#L1072-L1627",
                        "image and audio projectors"
                    }
                    a { href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/docs/multimodal/tts.md",
                        "speech models"
                    }
                    a { href: "https://github.com/ggml-org/llama.cpp/blob/{tag}/common/common.cpp#L1191-L1210",
                        "decision models"
                    }
                    a { href: "https://github.com/EricLBuehler/mistral.rs/blob/v0.9.5/docs/src/content/docs/reference/gguf-support.md",
                        "mistral.rs and GGUF"
                    }
                    a { href: "https://github.com/EricLBuehler/mistral.rs/blob/master/releases/v0.9.5/report.md",
                        "mistral.rs’s benchmark"
                    }
                    a { href: "https://github.com/ollama/ollama", "Ollama" }
                    a { href: "https://docs.vllm.ai/en/v0.36.0/", "vLLM’s documentation" }
                }
            }
        }
    }
}

/// Sources for the site and the server it describes.
pub struct Code;

impl Code {
    pub const LLAMA_CPP_TAG: &str = "b13805";
    pub const REPOSITORY: &str = "https://github.com/ShelbyJenkins/llm_client";
    pub const RESULTS: &str =
        "https://github.com/ShelbyJenkins/llm_client/blob/main/lmcpp/benches/RESULTS.md";
}
