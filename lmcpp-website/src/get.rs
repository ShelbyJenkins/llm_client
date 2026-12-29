use crate::page::Code;
use dioxus::prelude::*;

#[component]
pub fn Get() -> Element {
    rsx! {
        section { id: "get",
            div {
                div { class: "intro",
                    h1 { "Get lmcpp" }
                    p {
                        "Add it to your project. To build it, you need Rust and a C compiler, because some of its dependencies are written in C."
                    }
                }
                pre { tabindex: 0, "cargo add lmcpp" }
                a { class: "action", href: Code::REPOSITORY, "Read the code on GitHub" }
            }
        }
    }
}
