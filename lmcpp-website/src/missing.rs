use crate::page::Page;
use dioxus::prelude::*;

#[component]
pub fn Missing() -> Element {
    rsx! {
        section { id: "missing",
            div {
                h1 { "This page doesn’t exist" }
                p {
                    "Go to the "
                    a { href: Page::Overview.address(), "Overview" }
                    " or pick a page from the menu."
                }
            }
        }
    }
}
